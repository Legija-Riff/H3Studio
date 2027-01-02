//! MiniMax-H3 visual VAE decoder geometry ported from WanGP's
//! MiniMaxH3VideoViTDecoder3d and AutoencoderKLMiniMaxH3._decode.
//!
//! This module owns the exact token, RoPE, temporal chunk and spatial tile
//! geometry independently of GPU kernels. Decoder execution is built on top
//! of these validated plans.
use anyhow::{anyhow, Result};
use crate::model::H3VisualVaeConfig;
use crate::safetensors::MappedSafetensorsSet;

pub const H3_VIDEO_TILE_PIXELS: usize = 256;
pub const H3_VIDEO_TILE_OVERLAP_PIXELS: usize = 64;
pub const H3_VIDEO_PATCH_SIZE: usize = 16;
pub const H3_VIDEO_PATCH_SIZE_T: usize = 4;
pub const H3_VIDEO_DECODER_HIDDEN: usize = 2048;
pub const H3_VIDEO_DECODER_HEADS: usize = 32;
pub const H3_VIDEO_DECODER_HEAD_DIM: usize = 64;
pub const H3_VIDEO_DECODER_FFN: usize = 8192;
pub const H3_VIDEO_DECODER_LAYERS: usize = 36;
pub const H3_VIDEO_DECODER_REGISTER_TOKENS: usize = 4;
pub const H3_VIDEO_DECODER_ROPE_DIM: usize = 48;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VideoVaeTile {
    pub pixel_y: usize, pub pixel_x: usize,
    pub pixel_height: usize, pub pixel_width: usize,
    pub latent_y: usize, pub latent_x: usize,
    pub latent_height: usize, pub latent_width: usize,
    pub overlap_y: usize, pub overlap_x: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VideoVaeTileGrid {
    pub rows: Vec<VideoVaeTile>,
    pub row_count: usize,
    pub column_count: usize,
    pub height_overlaps: Vec<usize>,
    pub width_overlaps: Vec<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VideoVaeTemporalChunk {
    pub latent_start: usize,
    pub latent_count: usize,
    pub keep_start: usize,
    pub keep_end: usize,
    pub overlap_start: usize,
    pub overlap_end: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VideoVaeDecodePlan {
    pub latent_frames: usize, pub latent_height: usize, pub latent_width: usize,
    pub output_frames: usize, pub output_height: usize, pub output_width: usize,
    pub frame_pre_padding: usize, pub frame_overlap: usize,
    pub tokens_per_chunk: usize, pub token_overlap: usize,
    pub temporal_chunks: Vec<VideoVaeTemporalChunk>,
    pub tiles: VideoVaeTileGrid,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VideoVaeRopePosition { pub t: f32, pub h: f32, pub w: f32 }

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VideoVaeRopeAngles {
    /// 24 frequencies: 8 for each of temporal, vertical and horizontal axes.
    pub cos: [f32; 24],
    pub sin: [f32; 24],
}


#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VideoVaeTensorRequirement {
    pub name: String,
    pub shape: Vec<u64>,
    pub role: &'static str,
}

/// Full tensor schema for the 36-layer H3 visual ViT decoder and post-quant convolution.
pub fn decoder_tensor_requirements() -> Vec<VideoVaeTensorRequirement> {
    let mut r = Vec::with_capacity(441);
    let mut add = |name: String, shape: Vec<u64>, role: &'static str| r.push(VideoVaeTensorRequirement { name, shape, role });
    add("post_quant_conv.weight".into(), vec![24,24,1,1,1], "post-quant convolution");
    add("post_quant_conv.bias".into(), vec![24], "post-quant convolution bias");
    add("decoder.x_embedder.weight".into(), vec![2048,24], "latent embedding");
    add("decoder.x_embedder.bias".into(), vec![2048], "latent embedding bias");
    add("decoder.register_tokens".into(), vec![1,4,2048], "register tokens");
    add("decoder.norm_out.weight".into(), vec![2048], "output LayerNorm scale");
    add("decoder.norm_out.bias".into(), vec![2048], "output LayerNorm bias");
    add("decoder.proj_out.weight".into(), vec![3072,2048], "patch output projection");
    add("decoder.proj_out.bias".into(), vec![3072], "patch output bias");
    for i in 0..36 {
        let p = format!("decoder.transformer_blocks.{i}");
        add(format!("{p}.norm1.weight"), vec![2048], "attention RMSNorm");
        add(format!("{p}.attn.to_qkv.weight"), vec![6144,2048], "fused QKV");
        add(format!("{p}.attn.to_qkv.bias"), vec![6144], "fused QKV bias");
        add(format!("{p}.attn.to_out.weight"), vec![2048,2048], "attention output");
        add(format!("{p}.attn.to_out.bias"), vec![2048], "attention output bias");
        add(format!("{p}.scale1"), vec![2048], "attention residual scale");
        add(format!("{p}.norm2.weight"), vec![2048], "FFN RMSNorm");
        add(format!("{p}.ff.w1.weight"), vec![16384,2048], "SwiGLU expansion");
        add(format!("{p}.ff.w1.bias"), vec![16384], "SwiGLU expansion bias");
        add(format!("{p}.ff.w2.weight"), vec![2048,8192], "SwiGLU contraction");
        add(format!("{p}.ff.w2.bias"), vec![2048], "SwiGLU contraction bias");
        add(format!("{p}.scale2"), vec![2048], "FFN residual scale");
    }
    r
}

/// Full convolutional encoder tensor schema, derived from WanGP's
/// MiniMaxH3VideoEncoder3d and AutoencoderKLMiniMaxH3 modules.
fn push_encoder_conv_requirement(
    requirements: &mut Vec<VideoVaeTensorRequirement>,
    name: &str,
    input: usize,
    output: usize,
    kernel: [usize;3],
    role: &'static str,
) {
    requirements.push(VideoVaeTensorRequirement {
        name: format!("{name}.weight"),
        shape: vec![output as u64,input as u64,kernel[0] as u64,kernel[1] as u64,kernel[2] as u64],
        role,
    });
    requirements.push(VideoVaeTensorRequirement {
        name: format!("{name}.bias"),
        shape: vec![output as u64],
        role: "3D convolution bias",
    });
}

/// Full convolutional encoder tensor schema, derived from WanGP's
/// MiniMaxH3VideoEncoder3d and AutoencoderKLMiniMaxH3 modules.
pub fn encoder_tensor_requirements(config: &H3VisualVaeConfig) -> Result<Vec<VideoVaeTensorRequirement>> {
    config.validate_supported()?;
    if config.block_out_channels.len() != 6 || config.layers_per_block != 2 ||
        config.spatial_downsample_factors.len() != 6 || config.temporal_downsample_factors.len() != 6 {
        return Err(anyhow!("H3 video encoder requires six channel/downsample stages and two ResNet layers per stage"));
    }
    let mut requirements = Vec::with_capacity(120);
    let channels = &config.block_out_channels;
    push_encoder_conv_requirement(&mut requirements, "encoder.conv_in", config.in_channels, channels[0], [3,3,3], "encoder input convolution");
    for stage in 0..6 {
        let input_channels = if stage == 0 { channels[0] } else { channels[stage-1] };
        let output_channels = channels[stage];
        for layer in 0..config.layers_per_block {
            let input = if layer == 0 { input_channels } else { output_channels };
            let prefix = format!("encoder.down.{stage}.block.{layer}");
            for (name,width) in [("norm1",input),("norm2",output_channels)] {
                requirements.push(VideoVaeTensorRequirement { name:format!("{prefix}.{name}.weight"),shape:vec![width as u64],role:"frame-isolated GroupNorm scale" });
                requirements.push(VideoVaeTensorRequirement { name:format!("{prefix}.{name}.bias"),shape:vec![width as u64],role:"frame-isolated GroupNorm bias" });
            }
            push_encoder_conv_requirement(&mut requirements,&format!("{prefix}.conv1"),input,output_channels,[3,3,3],"causal ResNet convolution");
            push_encoder_conv_requirement(&mut requirements,&format!("{prefix}.conv2"),output_channels,output_channels,[3,3,3],"causal ResNet convolution");
            if input != output_channels {
                push_encoder_conv_requirement(&mut requirements,&format!("{prefix}.nin_shortcut"),input,output_channels,[1,1,1],"ResNet channel shortcut");
            }
        }
        if config.spatial_downsample_factors[stage] * config.temporal_downsample_factors[stage] > 1 {
            push_encoder_conv_requirement(&mut requirements,&format!("encoder.down.{stage}.downsample.conv"),output_channels,output_channels,[3,3,3],"causal strided downsample");
        }
    }
    let final_channels = *channels.last().ok_or_else(||anyhow!("encoder channel list is empty"))?;
    requirements.push(VideoVaeTensorRequirement { name:"encoder.norm_out.weight".into(),shape:vec![final_channels as u64],role:"final frame-isolated GroupNorm scale" });
    requirements.push(VideoVaeTensorRequirement { name:"encoder.norm_out.bias".into(),shape:vec![final_channels as u64],role:"final frame-isolated GroupNorm bias" });
    push_encoder_conv_requirement(&mut requirements,"encoder.conv_out",final_channels,2*config.latent_channels,[3,3,3],"encoder moments convolution");
    push_encoder_conv_requirement(&mut requirements,"quant_conv",2*config.latent_channels,2*config.latent_channels,[1,1,1],"posterior quantization convolution");
    Ok(requirements)
}

/// Metadata-only encoder preflight. The current inference path does not yet execute
/// these encoder layers; this verifies that a selected VAE contains the complete source schema.
pub fn validate_encoder_checkpoint(checkpoint: &MappedSafetensorsSet, config: &H3VisualVaeConfig) -> Result<String> {
    let requirements = encoder_tensor_requirements(config)?;
    let mut errors = Vec::new();
    let mut missing = 0usize;
    let mut dtypes = std::collections::BTreeMap::<String,usize>::new();
    for requirement in &requirements {
        match checkpoint.tensor_info(&requirement.name) {
            None => { missing += 1; errors.push(format!("missing {}", requirement.name)); }
            Some(info) => {
                if info.shape != requirement.shape {
                    errors.push(format!("{} shape {:?}, expected {:?}", requirement.name, info.shape, requirement.shape));
                }
                if !matches!(info.dtype.as_str(), "F32" | "F16" | "BF16") {
                    errors.push(format!("{} has unsupported encoder convolution dtype {}", requirement.name, info.dtype));
                }
                *dtypes.entry(info.dtype.clone()).or_default() += 1;
            }
        }
    }
    if !errors.is_empty() {
        let mut report = format!("H3 video encoder preflight failed: {} required tensors, {missing} missing, {} issues", requirements.len(), errors.len());
        for issue in errors.iter().take(30) { report.push_str(&format!("\\n{issue}")); }
        return Err(anyhow!(report));
    }
    Ok(format!("H3 VIDEO ENCODER CHECKPOINT SCHEMA PASSED — {} tensors across six causal 3D-convolution stages; {}. This validates checkpoint metadata only; CUDA encoder execution is not yet implemented.",
        requirements.len(), dtypes.iter().map(|(kind,count)|format!("{kind}={count}")).collect::<Vec<_>>().join(", ")))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VideoVaeEncodeClip {
    pub pixel_start: usize,
    pub source_frames: usize,
    pub padded_frames: usize,
    pub latent_start: usize,
    pub latent_frames: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VideoVaeEncodePlan {
    pub input_frames: usize,
    pub clip_length: usize,
    pub token_drop: usize,
    pub clips: Vec<VideoVaeEncodeClip>,
    pub latent_frames_before_drop: usize,
    pub latent_frames: usize,
}

/// Mirrors WanGP _encode: fixed 17-frame causal clips, repeat-last padding on
/// the final clip, concatenate each five-frame latent result, then drop three
/// trailing latent frames from the concatenated posterior moments.
pub fn plan_video_vae_encode(pixel_frames: usize, config: &H3VisualVaeConfig) -> Result<VideoVaeEncodePlan> {
    config.validate_supported()?;
    if pixel_frames == 0 { return Err(anyhow!("video VAE encoder requires at least one input frame")); }
    if config.clip_length == 0 { return Err(anyhow!("video VAE clip length must be nonzero")); }
    let temporal_factor = config.temporal_downsample_factors.iter().try_fold(1usize, |value,factor| {
        value.checked_mul(*factor).ok_or_else(||anyhow!("video VAE temporal compression overflow"))
    })?;
    let clip_latents = config.clip_length.checked_add(temporal_factor-1)
        .ok_or_else(||anyhow!("video VAE clip latent geometry overflow"))? / temporal_factor;
    let clip_count = pixel_frames.checked_add(config.clip_length-1)
        .ok_or_else(||anyhow!("video VAE clip count overflow"))? / config.clip_length;
    let before_drop = clip_count.checked_mul(clip_latents).ok_or_else(||anyhow!("video VAE latent frame count overflow"))?;
    if before_drop <= config.token_drop { return Err(anyhow!("video VAE temporal token drop removes all encoded latent frames")); }
    let mut clips = Vec::with_capacity(clip_count);
    for index in 0..clip_count {
        let start = index.checked_mul(config.clip_length).ok_or_else(||anyhow!("video VAE clip offset overflow"))?;
        let source = (pixel_frames-start).min(config.clip_length);
        clips.push(VideoVaeEncodeClip {
            pixel_start: start,
            source_frames: source,
            padded_frames: config.clip_length,
            latent_start: index*clip_latents,
            latent_frames: clip_latents,
        });
    }
    Ok(VideoVaeEncodePlan {
        input_frames: pixel_frames,
        clip_length: config.clip_length,
        token_drop: config.token_drop,
        clips,
        latent_frames_before_drop: before_drop,
        latent_frames: before_drop-config.token_drop,
    })
}

/// Metadata-only preflight; it does not load payloads or claim decoder execution.
pub fn validate_decoder_checkpoint(checkpoint: &MappedSafetensorsSet) -> Result<String> {
    let requirements = decoder_tensor_requirements();
    let mut errors = Vec::new();
    let mut missing = 0usize;
    let mut dtypes = std::collections::BTreeMap::<String,usize>::new();
    for r in &requirements {
        match checkpoint.tensor_info(&r.name) {
            None => { missing += 1; errors.push(format!("missing {}", r.name)); }
            Some(info) => {
                if info.shape != r.shape { errors.push(format!("{} shape {:?}, expected {:?}", r.name, info.shape, r.shape)); }
                if !matches!(info.dtype.as_str(), "F32" | "F16" | "BF16" | "I8") {
                    errors.push(format!("{} unsupported dtype {}", r.name, info.dtype));
                }
                *dtypes.entry(info.dtype.clone()).or_default() += 1;
                if info.dtype == "I8" && r.name.ends_with(".weight") {
                    let scale = format!("{}.weight_scale", r.name.trim_end_matches(".weight"));
                    if checkpoint.tensor_info(&scale).is_none() { errors.push(format!("{} missing INT8 scale {scale}", r.name)); }
                }
            }
        }
    }
    if !errors.is_empty() {
        let mut report = format!("H3 video decoder preflight failed: {} required tensors, {missing} missing, {} issues", requirements.len(), errors.len());
        for issue in errors.iter().take(30) { report.push_str(&format!("\n{issue}")); }
        return Err(anyhow!(report));
    }
    Ok(format!("H3 VIDEO DECODER PREFLIGHT PASSED — {} tensors, 36 layers, hidden 2048, 32 heads, FFN 8192; {}. Metadata only; GPU execution is not implemented.",
        requirements.len(), dtypes.iter().map(|(k,v)| format!("{k}={v}")).collect::<Vec<_>>().join(", ")))
}

/// Diffusers-compatible unpatchify: [B,T*H*W,3072] -> [B,3,T*4,H*16,W*16].
pub fn unpatchify_video_tokens(tokens: &[f32], batch: usize, frames: usize, height: usize, width: usize) -> Result<Vec<f32>> {
    if [batch,frames,height,width].contains(&0) { return Err(anyhow!("unpatchify dimensions must be nonzero")); }
    let n = batch.checked_mul(frames).and_then(|x|x.checked_mul(height)).and_then(|x|x.checked_mul(width))
        .ok_or_else(||anyhow!("video token count overflow"))?;
    let token_width = 3*4*16*16;
    if tokens.len() != n.checked_mul(token_width).ok_or_else(||anyhow!("video token buffer overflow"))? {
        return Err(anyhow!("video patch token buffer length does not match dimensions"));
    }
    let ot=frames*4; let oh=height*16; let ow=width*16;
    let mut out=vec![0.0f32; batch*3*ot*oh*ow];
    for b in 0..batch { for t in 0..frames { for y in 0..height { for x in 0..width {
        let token=(((b*frames+t)*height+y)*width+x)*token_width;
        for c in 0..3 { for pt in 0..4 { for py in 0..16 { for px in 0..16 {
            let src=token+(((c*4+pt)*16+py)*16+px);
            let dst=((((b*3+c)*ot+t*4+pt)*oh+y*16+py)*ow+x*16+px);
            out[dst]=tokens[src];
        }}}}
    }}}}
    Ok(out)
}


/// Upload a decoder parameter as FP32 for RMSNorm and residual-scale kernels.
fn upload_decoder_f32_parameter(cuda:&crate::native_cuda::NativeCuda,checkpoint:&MappedSafetensorsSet,name:&str,ordinal:i32)->Result<crate::native_cuda::DeviceTensor>{
 let info=checkpoint.tensor_info(name).ok_or_else(||anyhow!("missing decoder parameter {name}"))?;
 match info.dtype.as_str(){
  "F32"=>cuda.upload_f32_tensor(checkpoint,name,ordinal),
  "BF16"=>{let bytes=checkpoint.tensor_bytes(name)?;if bytes.len()%2!=0{return Err(anyhow!("{name} has a misaligned BF16 payload"));}let values=bytes.chunks_exact(2).map(|b|crate::dtype::bf16_to_f32(u16::from_le_bytes([b[0],b[1]]))).collect::<Vec<_>>();cuda.upload_f32_values(&values,info.shape.clone(),ordinal,name)}
  "F16"=>{let bytes=checkpoint.tensor_bytes(name)?;if bytes.len()%2!=0{return Err(anyhow!("{name} has a misaligned F16 payload"));}let values=bytes.chunks_exact(2).map(|b|crate::dtype::f16_to_f32(u16::from_le_bytes([b[0],b[1]]))).collect::<Vec<_>>();cuda.upload_f32_values(&values,info.shape.clone(),ordinal,name)}
  dtype=>Err(anyhow!("decoder parameter {name} has unsupported dtype {dtype}; expected F32, F16 or BF16"))
 }
}
fn decoder_zero_bf16(cuda:&crate::native_cuda::NativeCuda,shape:Vec<u64>,ordinal:i32,label:&str)->Result<crate::native_cuda::DeviceTensor>{
 let elements=shape.iter().try_fold(1usize,|n,d|n.checked_mul(*d as usize)).ok_or_else(||anyhow!("{label} shape overflow"))?;
 cuda.upload_bf16_values(&vec![0u16;elements],shape,ordinal,label)
}
fn decoder_linear_with_bias(cuda:&crate::native_cuda::NativeCuda,checkpoint:&MappedSafetensorsSet,input:&crate::native_cuda::DeviceTensor,rows:usize,input_width:usize,output_width:usize,prefix:&str,ordinal:i32)->Result<crate::native_cuda::DeviceTensor>{
 let weight_name=format!("{prefix}.weight");let bias_name=format!("{prefix}.bias");
 let info=checkpoint.tensor_info(&weight_name).ok_or_else(||anyhow!("missing decoder projection {weight_name}"))?;
 if info.dtype=="I8"{return Err(anyhow!("decoder projection {weight_name} is INT8; this path currently requires BF16/F16/F32 projection weights"));}
 if info.shape!=vec![output_width as u64,input_width as u64]{return Err(anyhow!("{weight_name} has shape {:?}, expected [{output_width},{input_width}]",info.shape));}
 let weight=cuda.upload_bf16_compatible_tensor(checkpoint,&weight_name,ordinal)?;
 let output=decoder_zero_bf16(cuda,vec![rows as u64,output_width as u64],ordinal,&format!("{prefix}.output"))?;
 cuda.run_linear_bf16(input,&weight,&output,rows,input_width,output_width)?;drop(weight);
 let bias=cuda.upload_bf16_compatible_tensor(checkpoint,&bias_name,ordinal)?;
 cuda.run_add_bias_bf16(&output,&bias,rows,output_width)?;
 Ok(output)
}

/// Execute all 36 MiniMax-H3 video-ViT blocks, final LayerNorm and patch
/// projection on CUDA. Input is BF16 [sequence,2048], already containing
/// patch embeddings, four learned register tokens and the zero class token.
/// RoPE tables are FP32 [sequence,48]. Output is BF16 [sequence,3072];
/// callers discard the five suffix rows and unpatchify the patch rows.
///
/// One block's parameters are resident at a time to bound VRAM. INT8 decoder
/// projections are rejected explicitly; H3 DiT ConvRot quantization is not
/// assumed to be compatible with this independent VAE architecture.
pub fn run_video_decoder_transformer_cuda(cuda:&crate::native_cuda::NativeCuda,checkpoint:&MappedSafetensorsSet,hidden:crate::native_cuda::DeviceTensor,cosine_values:&[f32],sine_values:&[f32])->Result<crate::native_cuda::DeviceTensor>{
 use crate::native_cuda::DeviceElementType;
 let sequence=usize::try_from(*hidden.shape.first().ok_or_else(||anyhow!("decoder hidden tensor has no sequence dimension"))?).map_err(|_|anyhow!("decoder sequence dimension overflow"))?;
 if sequence<H3_VIDEO_DECODER_REGISTER_TOKENS+2||hidden.shape!=vec![sequence as u64,2048]||hidden.element_type!=DeviceElementType::Bf16{return Err(anyhow!("decoder hidden state must be BF16 [sequence,2048] and include patch, register and class tokens"));}
 let table_len=sequence.checked_mul(48).ok_or_else(||anyhow!("decoder RoPE table size overflow"))?;
 if cosine_values.len()!=table_len||sine_values.len()!=table_len{return Err(anyhow!("decoder RoPE tables must both have shape [sequence,48]"));}
 if cosine_values.iter().chain(sine_values).any(|v|!v.is_finite()){return Err(anyhow!("decoder RoPE tables contain non-finite values"));}
 let _preflight=validate_decoder_checkpoint(checkpoint)?;
 for layer in 0..H3_VIDEO_DECODER_LAYERS {
  for suffix in ["attn.to_qkv.weight","attn.to_out.weight","ff.w1.weight","ff.w2.weight"] {
   let name=format!("decoder.transformer_blocks.{layer}.{suffix}");
   let info=checkpoint.tensor_info(&name).ok_or_else(||anyhow!("missing decoder projection {name}"))?;
   if info.dtype=="I8" { return Err(anyhow!("decoder projection {name} uses INT8; this implementation supports BF16/F16/F32 decoder weights only")); }
  }
 }
 let ordinal=hidden.ordinal;
 let cosine=cuda.upload_f32_values(cosine_values,vec![sequence as u64,48],ordinal,"video decoder RoPE cosine")?;
 let sine=cuda.upload_f32_values(sine_values,vec![sequence as u64,48],ordinal,"video decoder RoPE sine")?;
 let unit_qk=cuda.upload_f32_values(&[1.0f32;64],vec![64],ordinal,"video decoder non-affine QK RMSNorm")?;
 let mut current=hidden;
 for layer in 0..H3_VIDEO_DECODER_LAYERS{
  let p=format!("decoder.transformer_blocks.{layer}");
  let norm1_weight=upload_decoder_f32_parameter(cuda,checkpoint,&format!("{p}.norm1.weight"),ordinal)?;
  let norm1=decoder_zero_bf16(cuda,vec![sequence as u64,2048],ordinal,"video decoder norm1")?;
  cuda.run_rmsnorm_bf16_f32weight(&current,&norm1_weight,&norm1,sequence,2048,1e-5)?;drop(norm1_weight);
  let fused=decoder_linear_with_bias(cuda,checkpoint,&norm1,sequence,2048,6144,&format!("{p}.attn.to_qkv"),ordinal)?;drop(norm1);
  let q=decoder_zero_bf16(cuda,vec![sequence as u64,2048],ordinal,"video decoder Q")?;
  let k=decoder_zero_bf16(cuda,vec![sequence as u64,2048],ordinal,"video decoder K")?;
  let v=decoder_zero_bf16(cuda,vec![sequence as u64,2048],ordinal,"video decoder V")?;
  cuda.split_qkv_interleaved_head_dim_bf16(&fused,&q,&k,&v,sequence,32,64)?;drop(fused);
  let qn=decoder_zero_bf16(cuda,vec![sequence as u64,2048],ordinal,"video decoder normalized Q")?;
  let kn=decoder_zero_bf16(cuda,vec![sequence as u64,2048],ordinal,"video decoder normalized K")?;
  cuda.run_rmsnorm_bf16_f32weight(&q,&unit_qk,&qn,sequence*32,64,1e-5)?;
  cuda.run_rmsnorm_bf16_f32weight(&k,&unit_qk,&kn,sequence*32,64,1e-5)?;drop(q);drop(k);
  let qr=decoder_zero_bf16(cuda,vec![sequence as u64,2048],ordinal,"video decoder rotary Q")?;
  let kr=decoder_zero_bf16(cuda,vec![sequence as u64,2048],ordinal,"video decoder rotary K")?;
  cuda.run_rope_tables_bf16(&qn,&cosine,&sine,&qr,sequence,32,64,48)?;
  cuda.run_rope_tables_bf16(&kn,&cosine,&sine,&kr,sequence,32,64,48)?;drop(qn);drop(kn);
  let attended=decoder_zero_bf16(cuda,vec![sequence as u64,2048],ordinal,"video decoder attention output")?;
  cuda.run_attention_tiled_head_dim64_bf16(&qr,&kr,&v,None,&attended,sequence,32)?;drop(qr);drop(kr);drop(v);
  let attention_branch=decoder_linear_with_bias(cuda,checkpoint,&attended,sequence,2048,2048,&format!("{p}.attn.to_out"),ordinal)?;drop(attended);
  let scale1=upload_decoder_f32_parameter(cuda,checkpoint,&format!("{p}.scale1"),ordinal)?;
  let after_attention=decoder_zero_bf16(cuda,vec![sequence as u64,2048],ordinal,"video decoder attention residual")?;
  cuda.run_scaled_residual_bf16(&current,&attention_branch,&scale1,&after_attention,sequence,2048)?;drop(attention_branch);drop(scale1);
  let norm2_weight=upload_decoder_f32_parameter(cuda,checkpoint,&format!("{p}.norm2.weight"),ordinal)?;
  let norm2=decoder_zero_bf16(cuda,vec![sequence as u64,2048],ordinal,"video decoder norm2")?;
  cuda.run_rmsnorm_bf16_f32weight(&after_attention,&norm2_weight,&norm2,sequence,2048,1e-5)?;drop(norm2_weight);
  let expanded=decoder_linear_with_bias(cuda,checkpoint,&norm2,sequence,2048,16384,&format!("{p}.ff.w1"),ordinal)?;drop(norm2);
  let activated=decoder_zero_bf16(cuda,vec![sequence as u64,8192],ordinal,"video decoder SwiGLU")?;
  cuda.run_swiglu_gate_value_bf16(&expanded,&activated,sequence,8192)?;drop(expanded);
  let ffn_branch=decoder_linear_with_bias(cuda,checkpoint,&activated,sequence,8192,2048,&format!("{p}.ff.w2"),ordinal)?;drop(activated);
  let scale2=upload_decoder_f32_parameter(cuda,checkpoint,&format!("{p}.scale2"),ordinal)?;
  let next=decoder_zero_bf16(cuda,vec![sequence as u64,2048],ordinal,"video decoder FFN residual")?;
  cuda.run_scaled_residual_bf16(&after_attention,&ffn_branch,&scale2,&next,sequence,2048)?;
  drop(after_attention);drop(ffn_branch);drop(scale2);current=next;
 }
 drop(cosine);drop(sine);drop(unit_qk);
 let norm_weight=upload_decoder_f32_parameter(cuda,checkpoint,"decoder.norm_out.weight",ordinal)?;
 let norm_bias=upload_decoder_f32_parameter(cuda,checkpoint,"decoder.norm_out.bias",ordinal)?;
 let normalized=decoder_zero_bf16(cuda,vec![sequence as u64,2048],ordinal,"video decoder output LayerNorm")?;
 cuda.run_layernorm_bf16(&current,&norm_weight,&norm_bias,&normalized,sequence,2048,1e-5)?;
 drop(current);drop(norm_weight);drop(norm_bias);
 decoder_linear_with_bias(cuda,checkpoint,&normalized,sequence,2048,3072,"decoder.proj_out",ordinal)
}


/// Convert a checkpoint matrix-like tensor to BF16 while assigning the
/// requested logical shape. Used for Conv3d 1x1x1 weights, whose safetensors
/// shape is [out,in,1,1,1] but whose CUDA GEMM view is [out,in].
fn upload_decoder_bf16_reshaped(cuda:&crate::native_cuda::NativeCuda,checkpoint:&MappedSafetensorsSet,name:&str,shape:Vec<u64>,ordinal:i32)->Result<crate::native_cuda::DeviceTensor>{
 let info=checkpoint.tensor_info(name).ok_or_else(||anyhow!("missing decoder tensor {name}"))?;
 let count=shape.iter().try_fold(1usize,|n,d|n.checked_mul(*d as usize)).ok_or_else(||anyhow!("{name} requested shape overflow"))?;
 let source_count=info.shape.iter().try_fold(1usize,|n,d|n.checked_mul(*d as usize)).ok_or_else(||anyhow!("{name} checkpoint shape overflow"))?;
 if source_count!=count{return Err(anyhow!("{name} has {} values, requested view requires {count}",source_count));}
 let bytes=checkpoint.tensor_bytes(name)?;
 let values=match info.dtype.as_str(){
  "BF16"=>{if bytes.len()!=count*2{return Err(anyhow!("{name} BF16 payload length mismatch"));}bytes.chunks_exact(2).map(|b|u16::from_le_bytes([b[0],b[1]])).collect::<Vec<_>>()},
  "F16"=>{if bytes.len()!=count*2{return Err(anyhow!("{name} F16 payload length mismatch"));}bytes.chunks_exact(2).map(|b|crate::dtype::f32_to_bf16(crate::dtype::f16_to_f32(u16::from_le_bytes([b[0],b[1]])))).collect::<Vec<_>>()},
  "F32"=>{if bytes.len()!=count*4{return Err(anyhow!("{name} F32 payload length mismatch"));}bytes.chunks_exact(4).map(|b|crate::dtype::f32_to_bf16(f32::from_le_bytes([b[0],b[1],b[2],b[3]]))).collect::<Vec<_>>()},
  dtype=>return Err(anyhow!("{name} has unsupported dtype {dtype}; expected BF16/F16/F32")),
 };
 cuda.upload_bf16_values(&values,shape,ordinal,name)
}

/// Convert H3 transformer-normalized video latents back to the visual VAE's
/// native latent domain. MiniMax-H3 uses per-channel mean/std normalization,
/// not a scalar VAE scaling factor: z_vae = z_model * latents_std + latents_mean.
/// Input and output are channel-first [24,T,H,W].
pub fn denormalize_video_vae_latents(latent:&[f32],config:&H3VisualVaeConfig,frames:usize,height:usize,width:usize)->Result<Vec<f32>>{
 if frames==0||height==0||width==0{return Err(anyhow!("video latent dimensions must be nonzero"));}
 if config.latents_mean.len()!=24||config.latents_std.len()!=24{return Err(anyhow!("H3 visual VAE latent mean/std must each contain 24 channels; got mean={} std={}",config.latents_mean.len(),config.latents_std.len()));}
 if config.latents_mean.iter().any(|v|!v.is_finite())||config.latents_std.iter().any(|v|!v.is_finite()||*v<=0.0){return Err(anyhow!("H3 visual VAE latent normalization contains non-finite means or non-positive/non-finite standard deviations"));}
 let plane=frames.checked_mul(height).and_then(|n|n.checked_mul(width)).ok_or_else(||anyhow!("video latent plane size overflow"))?;
 let expected=24usize.checked_mul(plane).ok_or_else(||anyhow!("video latent size overflow"))?;
 if latent.len()!=expected{return Err(anyhow!("normalized H3 video latent has {} values, expected {expected}",latent.len()));}
 if latent.iter().any(|v|!v.is_finite()){return Err(anyhow!("normalized H3 video latent contains non-finite values"));}
 let mut output=vec![0.0f32;expected];
 for channel in 0..24{let start=channel*plane;let mean=config.latents_mean[channel];let std=config.latents_std[channel];for index in 0..plane{output[start+index]=latent[start+index]*std+mean;}}
 if output.iter().any(|v|!v.is_finite()){return Err(anyhow!("denormalized H3 video latent contains non-finite values"));}
 Ok(output)
}

/// Pack H3 latent storage [24,T,H,W] into the decoder's contiguous
/// token-major [T*H*W,24] BF16 input layout.
pub fn pack_video_vae_latent_channel_first(latent:&[f32],frames:usize,height:usize,width:usize)->Result<Vec<u16>>{
 if frames==0||height==0||width==0{return Err(anyhow!("video latent dimensions must be nonzero"));}
 let voxels=frames.checked_mul(height).and_then(|v|v.checked_mul(width)).ok_or_else(||anyhow!("video latent voxel count overflow"))?;
 let expected=voxels.checked_mul(24).ok_or_else(||anyhow!("video latent element count overflow"))?;
 if latent.len()!=expected{return Err(anyhow!("channel-first video latent has {} values, expected {expected}",latent.len()));}
 if latent.iter().any(|v|!v.is_finite()){return Err(anyhow!("channel-first video latent contains non-finite values"));}
 let mut packed=vec![0u16;expected];
 for t in 0..frames{for y in 0..height{for x in 0..width{
  let token=(t*height+y)*width+x;
  for c in 0..24{let source=((c*frames+t)*height+y)*width+x;packed[token*24+c]=crate::dtype::f32_to_bf16(latent[source]);}
 }}}
 Ok(packed)
}

/// Decode one spatial/temporal tile through post-quant convolution, patch
/// embedding, learned register-token append, all 36 transformer blocks and
/// final patch projection. The latent tile is BF16 [frames*height*width,24].
/// Returned pixels are FP32 channel-first [3,frames*4,height*16,width*16].
///
/// The caller owns temporal chunk scheduling, spatial tile overlap blending,
/// and clip cross-fading; this function is the executable single-tile core.
pub fn decode_video_vae_tile_cuda(cuda:&crate::native_cuda::NativeCuda,checkpoint:&MappedSafetensorsSet,latent:crate::native_cuda::DeviceTensor,frames:usize,height:usize,width:usize)->Result<Vec<f32>>{
 use crate::native_cuda::DeviceElementType;
 if frames==0||height==0||width==0{return Err(anyhow!("video VAE tile dimensions must be nonzero"));}
 let patch_count=frames.checked_mul(height).and_then(|v|v.checked_mul(width)).ok_or_else(||anyhow!("video VAE tile token count overflow"))?;
 if latent.shape!=vec![patch_count as u64,24]||latent.element_type!=DeviceElementType::Bf16{return Err(anyhow!("video VAE latent tile must be BF16 [frames*height*width,24]"));}
 validate_decoder_checkpoint(checkpoint)?;
 let ordinal=latent.ordinal;
 // post_quant_conv is a 1x1x1 Conv3d, equivalent to a per-voxel 24->24 GEMM.
 let post_weight=upload_decoder_bf16_reshaped(cuda,checkpoint,"post_quant_conv.weight",vec![24,24],ordinal)?;
 let post_bias=cuda.upload_bf16_compatible_tensor(checkpoint,"post_quant_conv.bias",ordinal)?;
 let post_quant=decoder_zero_bf16(cuda,vec![patch_count as u64,24],ordinal,"video VAE post-quant output")?;
 cuda.run_linear_bf16(&latent,&post_weight,&post_quant,patch_count,24,24)?;
 cuda.run_add_bias_bf16(&post_quant,&post_bias,patch_count,24)?;
 drop(latent);drop(post_weight);drop(post_bias);
 let patches=decoder_linear_with_bias(cuda,checkpoint,&post_quant,patch_count,24,2048,"decoder.x_embedder",ordinal)?;
 drop(post_quant);
 let registers=cuda.upload_bf16_compatible_tensor(checkpoint,"decoder.register_tokens",ordinal)?;
 let sequence=patch_count.checked_add(H3_VIDEO_DECODER_REGISTER_TOKENS+1).ok_or_else(||anyhow!("video decoder sequence overflow"))?;
 let hidden=decoder_zero_bf16(cuda,vec![sequence as u64,2048],ordinal,"video decoder tokens with suffix")?;
 cuda.append_video_decoder_register_tokens_bf16(&patches,&registers,&hidden,patch_count,2048,H3_VIDEO_DECODER_REGISTER_TOKENS)?;
 drop(patches);drop(registers);
 let layout=VideoVaeDecoderLayout::new(frames,height,width)?;
 let (cosine,sine)=layout.rotary_tables(100.0)?;
 let projected=run_video_decoder_transformer_cuda(cuda,checkpoint,hidden,&cosine,&sine)?;
 let decoded=cuda.download_bf16_as_f32(&projected)?;
 let patch_values=patch_count.checked_mul(3072).ok_or_else(||anyhow!("video VAE decoded patch size overflow"))?;
 if decoded.len()!=sequence*3072||patch_values>decoded.len(){return Err(anyhow!("video VAE decoder returned an unexpected patch projection size"));}
 unpatchify_video_tokens(&decoded[..patch_values],1,frames,height,width)
}



/// Cross-fade the leading overlap of a new temporal decoder chunk against
/// the retained tail of the previous chunk. Buffers are channel-first
/// [3,frames,height,width]; the current chunk is modified in place.
pub fn blend_video_vae_temporal_overlap_f32(previous_tail:&[f32],current:&mut [f32],current_frames:usize,overlap_frames:usize,height:usize,width:usize)->Result<()>{
 if current_frames==0||height==0||width==0||overlap_frames==0||overlap_frames>current_frames{return Err(anyhow!("invalid temporal video overlap geometry"));}
 let frame_values=3usize.checked_mul(height).and_then(|v|v.checked_mul(width)).ok_or_else(||anyhow!("temporal frame size overflow"))?;
 let previous_values=frame_values.checked_mul(overlap_frames).ok_or_else(||anyhow!("previous overlap size overflow"))?;
 let current_values=frame_values.checked_mul(current_frames).ok_or_else(||anyhow!("current chunk size overflow"))?;
 if previous_tail.len()!=previous_values||current.len()!=current_values{return Err(anyhow!("temporal overlap buffers do not match their declared geometry"));}
 for c in 0..3{for frame in 0..overlap_frames{
  let weight=frame as f32/overlap_frames as f32;
  let offset=(c*overlap_frames+frame)*height*width;
  let current_offset=(c*current_frames+frame)*height*width;
  for pixel in 0..height*width{current[current_offset+pixel]=previous_tail[offset+pixel]*(1.0-weight)+current[current_offset+pixel]*weight;}
 }}
 Ok(())
}

/// Blend two decoder tile edges with the same linear weights as WanGP's
/// _blend: previous tile weight decreases from 1 to 1/extent, current tile
/// weight increases from 0 to (extent-1)/extent.
fn blend_tile_vertical_f32(previous:&[f32],current:&mut [f32],frames:usize,height:usize,width:usize,extent:usize)->Result<()>{
 if extent>height||previous.len()!=3*frames*height*width||current.len()!=previous.len(){return Err(anyhow!("invalid vertical video tile blend buffers"));}
 for c in 0..3{for t in 0..frames{for y in 0..extent{let w=y as f32/extent as f32;for x in 0..width{
  let a=((c*frames+t)*height+(height-extent+y))*width+x;
  let b=((c*frames+t)*height+y)*width+x;
  current[b]=previous[a]*(1.0-w)+current[b]*w;
 }}}}
 Ok(())
}
fn blend_tile_horizontal_f32(previous:&[f32],current:&mut [f32],frames:usize,height:usize,width:usize,extent:usize)->Result<()>{
 if extent>width||previous.len()!=3*frames*height*width||current.len()!=previous.len(){return Err(anyhow!("invalid horizontal video tile blend buffers"));}
 for c in 0..3{for t in 0..frames{for y in 0..height{for x in 0..extent{let w=x as f32/extent as f32;
  let a=((c*frames+t)*height+y)*width+(width-extent+x);
  let b=((c*frames+t)*height+y)*width+x;
  current[b]=previous[a]*(1.0-w)+current[b]*w;
 }}}}
 Ok(())
}

/// Stitch row-major decoded tiles into [3,frames,height,width], applying the
/// same sequential vertical-then-horizontal overlap blends as WanGP.
pub fn stitch_video_vae_tiles_f32(tiles:&[Vec<f32>],grid:&VideoVaeTileGrid,frames:usize,output_height:usize,output_width:usize)->Result<Vec<f32>>{
 if frames==0||output_height==0||output_width==0||grid.row_count==0||grid.column_count==0{return Err(anyhow!("invalid video tile stitch dimensions"));}
 if tiles.len()!=grid.rows.len()||tiles.len()!=grid.row_count*grid.column_count{return Err(anyhow!("decoded tile count does not match the tile grid"));}
 let output_len=3usize.checked_mul(frames).and_then(|n|n.checked_mul(output_height)).and_then(|n|n.checked_mul(output_width)).ok_or_else(||anyhow!("stitched video size overflow"))?;
 let mut output=vec![0.0f32;output_len];
 for row in 0..grid.row_count{for col in 0..grid.column_count{
  let index=row*grid.column_count+col;let tile_info=grid.rows[index];
  let expected=3usize.checked_mul(frames).and_then(|n|n.checked_mul(tile_info.pixel_height)).and_then(|n|n.checked_mul(tile_info.pixel_width)).ok_or_else(||anyhow!("tile output size overflow"))?;
  if tiles[index].len()!=expected{return Err(anyhow!("decoded tile {index} has {} values, expected {expected}",tiles[index].len()));}
  let mut tile=tiles[index].clone();
  if row>0{let previous=&tiles[(row-1)*grid.column_count+col];blend_tile_vertical_f32(previous,&mut tile,frames,tile_info.pixel_height,tile_info.pixel_width,grid.height_overlaps[row-1])?;}
  if col>0{let previous=&tiles[row*grid.column_count+col-1];blend_tile_horizontal_f32(previous,&mut tile,frames,tile_info.pixel_height,tile_info.pixel_width,grid.width_overlaps[col-1])?;}
  let trim_h=if row+1<grid.row_count{grid.height_overlaps[row]}else{0};
  let trim_w=if col+1<grid.column_count{grid.width_overlaps[col]}else{0};
  let keep_h=tile_info.pixel_height.checked_sub(trim_h).ok_or_else(||anyhow!("vertical tile trim exceeds tile height"))?;
  let keep_w=tile_info.pixel_width.checked_sub(trim_w).ok_or_else(||anyhow!("horizontal tile trim exceeds tile width"))?;
  if tile_info.pixel_y+keep_h>output_height||tile_info.pixel_x+keep_w>output_width{return Err(anyhow!("stitched tile extends beyond output dimensions"));}
  for c in 0..3{for t in 0..frames{for y in 0..keep_h{let src=((c*frames+t)*tile_info.pixel_height+y)*tile_info.pixel_width;let dst=((c*frames+t)*output_height+tile_info.pixel_y+y)*output_width+tile_info.pixel_x;output[dst..dst+keep_w].copy_from_slice(&tile[src..src+keep_w]);}}}
 }}
 Ok(output)
}


/// Extract one temporal/spatial latent tile from channel-first [24,T,H,W]
/// storage. Temporal indices beyond the source are padded by repeating the
/// final latent frame, matching WanGP's final-clip padding.
fn extract_video_latent_tile(latent:&[f32],source_frames:usize,source_height:usize,source_width:usize,start_frame:usize,frames:usize,tile:&VideoVaeTile)->Result<Vec<f32>>{
 let expected=24usize.checked_mul(source_frames).and_then(|n|n.checked_mul(source_height)).and_then(|n|n.checked_mul(source_width)).ok_or_else(||anyhow!("source latent size overflow"))?;
 if latent.len()!=expected||frames==0||tile.latent_height==0||tile.latent_width==0||tile.latent_y+tile.latent_height>source_height||tile.latent_x+tile.latent_width>source_width{return Err(anyhow!("latent tile extraction geometry does not match source latent"));}
 let count=24usize.checked_mul(frames).and_then(|n|n.checked_mul(tile.latent_height)).and_then(|n|n.checked_mul(tile.latent_width)).ok_or_else(||anyhow!("latent tile size overflow"))?;
 let mut out=vec![0.0f32;count];
 for c in 0..24{for t in 0..frames{let source_t=(start_frame+t).min(source_frames-1);for y in 0..tile.latent_height{for x in 0..tile.latent_width{
  let src=((c*source_frames+source_t)*source_height+tile.latent_y+y)*source_width+tile.latent_x+x;
  let dst=((c*frames+t)*tile.latent_height+y)*tile.latent_width+x;
  out[dst]=latent[src];
 }}}}
 Ok(out)
}
fn copy_video_vae_frame_range(source:&[f32],source_frames:usize,height:usize,width:usize,start:usize,count:usize)->Result<Vec<f32>>{
 let frame_values=height.checked_mul(width).ok_or_else(||anyhow!("video frame size overflow"))?;
 let expected=3usize.checked_mul(source_frames).and_then(|n|n.checked_mul(frame_values)).ok_or_else(||anyhow!("decoded video chunk size overflow"))?;
 if source.len()!=expected||count==0||start.checked_add(count).is_none_or(|v|v>source_frames){return Err(anyhow!("decoded video frame slice is outside the chunk"));}
 let mut out=vec![0.0f32;3*count*frame_values];
 for c in 0..3{let src=(c*source_frames+start)*frame_values;let dst=c*count*frame_values;out[dst..dst+count*frame_values].copy_from_slice(&source[src..src+count*frame_values]);}
 Ok(out)
}
fn append_video_vae_frames(output:&mut [f32],output_frames:usize,source:&[f32],source_frames:usize,height:usize,width:usize,position:usize)->Result<usize>{
 let frame_values=height.checked_mul(width).ok_or_else(||anyhow!("video frame size overflow"))?;
 if source.len()!=3*source_frames*frame_values||output.len()!=3*output_frames*frame_values{return Err(anyhow!("temporal append buffers have invalid dimensions"));}
 if position>=output_frames{return Ok(0);}
 let copied=source_frames.min(output_frames-position);
 for c in 0..3{let src=c*source_frames*frame_values;let dst=(c*output_frames+position)*frame_values;output[dst..dst+copied*frame_values].copy_from_slice(&source[src..src+copied*frame_values]);}
 Ok(copied)
}

/// Full MiniMax-H3 video VAE decode over temporal chunks and 256px spatial
/// tiles. Input latents are FP32 channel-first [24,T,H,W], output is FP32
/// channel-first [3,decoded_frames,decoded_height,decoded_width]. The CUDA
/// transformer weights are streamed per tile and per layer; spatial tile
/// blends and temporal chunk cross-fades are performed on the CPU.
pub fn decode_video_vae_cuda(cuda:&crate::native_cuda::NativeCuda,checkpoint:&MappedSafetensorsSet,latent_channel_first:&[f32],config:&H3VisualVaeConfig,ordinal:i32,latent_frames:usize,latent_height:usize,latent_width:usize)->Result<Vec<f32>>{
 if latent_channel_first.len()!=24usize.checked_mul(latent_frames).and_then(|n|n.checked_mul(latent_height)).and_then(|n|n.checked_mul(latent_width)).ok_or_else(||anyhow!("video latent size overflow"))?{return Err(anyhow!("H3 video latent must have channel-first shape [24,T,H,W]"));}
 if latent_channel_first.iter().any(|v|!v.is_finite()){return Err(anyhow!("H3 video latent contains non-finite values"));}
 let plan=VideoVaeDecodePlan::new(config,latent_frames,latent_height,latent_width)?;
 let mut output=vec![0.0f32;3*plan.output_frames*plan.output_height*plan.output_width];
 let single_still=latent_frames==1;
 let specs=if single_still{vec![VideoVaeTemporalChunk{latent_start:0,latent_count:config.clip_length.div_ceil(H3_VIDEO_PATCH_SIZE_T),keep_start:plan.frame_pre_padding,keep_end:plan.frame_pre_padding+1,overlap_start:0,overlap_end:0}]}else{plan.temporal_chunks.clone()};
 let mut output_position=0usize;
 let mut previous_overlap:Option<Vec<f32>>=None;
 for (chunk_index,chunk) in specs.iter().enumerate(){
  let decoded_frames=chunk.latent_count.checked_mul(H3_VIDEO_PATCH_SIZE_T).ok_or_else(||anyhow!("decoded temporal chunk size overflow"))?;
  let mut decoded_tiles=Vec::with_capacity(plan.tiles.rows.len());
  for tile in &plan.tiles.rows{
   let tile_latent=extract_video_latent_tile(latent_channel_first,latent_frames,latent_height,latent_width,chunk.latent_start,chunk.latent_count,tile)?;
   let packed=pack_video_vae_latent_channel_first(&tile_latent,chunk.latent_count,tile.latent_height,tile.latent_width)?;
   let device_latent=cuda.upload_bf16_values(&packed,vec![(chunk.latent_count*tile.latent_height*tile.latent_width) as u64,24],ordinal,"H3 video VAE latent tile")?;
   let pixels=decode_video_vae_tile_cuda(cuda,checkpoint,device_latent,chunk.latent_count,tile.latent_height,tile.latent_width)?;
   decoded_tiles.push(pixels);
  }
  let decoded_chunk=stitch_video_vae_tiles_f32(&decoded_tiles,&plan.tiles,decoded_frames,plan.output_height,plan.output_width)?;
  let keep_count=chunk.keep_end.checked_sub(chunk.keep_start).ok_or_else(||anyhow!("invalid temporal keep range"))?;
  let mut core=copy_video_vae_frame_range(&decoded_chunk,decoded_frames,plan.output_height,plan.output_width,chunk.keep_start,keep_count)?;
  if chunk_index>0&&plan.frame_overlap>0{
   let previous=previous_overlap.as_ref().ok_or_else(||anyhow!("missing previous VAE overlap frames"))?;
   blend_video_vae_temporal_overlap_f32(previous,&mut core,keep_count,plan.frame_overlap,plan.output_height,plan.output_width)?;
  }
  output_position+=append_video_vae_frames(&mut output,plan.output_frames,&core,keep_count,plan.output_height,plan.output_width,output_position)?;
  if !single_still&&plan.frame_overlap>0{
   let overlap_count=chunk.overlap_end.checked_sub(chunk.overlap_start).ok_or_else(||anyhow!("invalid temporal overlap range"))?;
   if overlap_count!=plan.frame_overlap{return Err(anyhow!("temporal overlap range has {overlap_count} frames, expected {}",plan.frame_overlap));}
   previous_overlap=Some(copy_video_vae_frame_range(&decoded_chunk,decoded_frames,plan.output_height,plan.output_width,chunk.overlap_start,overlap_count)?);
  }
 }
 if !single_still{
  if let Some(tail)=previous_overlap{output_position+=append_video_vae_frames(&mut output,plan.output_frames,&tail,plan.frame_overlap,plan.output_height,plan.output_width,output_position)?;}
 }
 if output_position!=plan.output_frames{return Err(anyhow!("H3 VAE decoded {output_position} output frames, expected {}",plan.output_frames));}
 Ok(output)
}

impl H3VisualVaeConfig {
    pub fn decoder_spatial_compression(&self) -> usize { self.spatial_downsample_factors.iter().product() }
    pub fn decoder_temporal_compression(&self) -> usize { self.temporal_downsample_factors.iter().product() }
}

impl VideoVaeTileGrid {
    /// WanGP split geometry: 256px tiles, 64px minimum overlap, excess
    /// distributed in whole 16px latent-aligned increments.
    pub fn new(height: usize, width: usize, tile_size: usize, min_overlap: usize, alignment: usize) -> Result<Self> {
        if height == 0 || width == 0 || tile_size == 0 || alignment == 0 || min_overlap >= tile_size {
            return Err(anyhow!("invalid H3 VAE tile geometry"));
        }
        let (ys, yh, yo) = split_axis(height, tile_size, min_overlap, alignment)?;
        let (xs, xw, xo) = split_axis(width, tile_size, min_overlap, alignment)?;
        let mut rows = Vec::with_capacity(ys.len() * xs.len());
        for (ri, (&py, &ph)) in ys.iter().zip(&yh).enumerate() {
            for (ci, (&px, &pw)) in xs.iter().zip(&xw).enumerate() {
                rows.push(VideoVaeTile {
                    pixel_y: py, pixel_x: px, pixel_height: ph, pixel_width: pw,
                    latent_y: py / alignment, latent_x: px / alignment,
                    latent_height: ph / alignment, latent_width: pw / alignment,
                    overlap_y: if ri == 0 { 0 } else { yo[ri - 1] },
                    overlap_x: if ci == 0 { 0 } else { xo[ci - 1] },
                });
            }
        }
        Ok(Self { rows, row_count: ys.len(), column_count: xs.len(), height_overlaps: yo, width_overlaps: xo })
    }
}

fn split_axis(length: usize, tile_size: usize, min_overlap: usize, alignment: usize) -> Result<(Vec<usize>, Vec<usize>, Vec<usize>)> {
    if length <= tile_size { return Ok((vec![0], vec![length], Vec::new())); }
    let mut count = length.div_ceil(tile_size);
    loop {
        let covered = tile_size.checked_mul(count).ok_or_else(|| anyhow!("tile extent overflow"))?;
        let overlap = min_overlap.checked_mul(count - 1).ok_or_else(|| anyhow!("tile overlap overflow"))?;
        if covered.saturating_sub(overlap) >= length { break; }
        count = count.checked_add(1).ok_or_else(|| anyhow!("tile count overflow"))?;
    }
    let mut overlaps = vec![min_overlap; count - 1];
    let remaining = tile_size * count - overlaps.iter().sum::<usize>() - length;
    if remaining % alignment != 0 { return Err(anyhow!("H3 tile slack is not aligned to latent compression")); }
    for i in 0..(remaining / alignment) { overlaps[i % (count - 1)] += alignment; }
    let mut starts = Vec::with_capacity(count);
    starts.push(0);
    for overlap in &overlaps { starts.push(starts.last().copied().unwrap() + tile_size - overlap); }
    Ok((starts, vec![tile_size; count], overlaps))
}

impl VideoVaeDecodePlan {
    /// Build the exact temporal and spatial schedule for channel-first [24,T,H,W] latents.
    pub fn new(config: &H3VisualVaeConfig, latent_frames: usize, latent_height: usize, latent_width: usize) -> Result<Self> {
        config.validate_supported()?;
        if latent_frames == 0 || latent_height == 0 || latent_width == 0 {
            return Err(anyhow!("H3 video VAE latent dimensions must all be nonzero"));
        }
        let spatial = config.decoder_spatial_compression();
        let temporal = config.decoder_temporal_compression();
        if spatial != H3_VIDEO_PATCH_SIZE || temporal != H3_VIDEO_PATCH_SIZE_T {
            return Err(anyhow!("H3 decoder patch geometry mismatch: spatial={spatial}, temporal={temporal}"));
        }
        let output_height = latent_height.checked_mul(spatial).ok_or_else(|| anyhow!("decoded height overflow"))?;
        let output_width = latent_width.checked_mul(spatial).ok_or_else(|| anyhow!("decoded width overflow"))?;
        let tiles = VideoVaeTileGrid::new(output_height, output_width, H3_VIDEO_TILE_PIXELS, H3_VIDEO_TILE_OVERLAP_PIXELS, spatial)?;

        let tokens_per_chunk = config.clip_length.div_ceil(temporal);
        let token_overlap = (tokens_per_chunk - config.token_drop % tokens_per_chunk) % tokens_per_chunk;
        let frame_pre_padding = (temporal - config.clip_length % temporal) % temporal;
        let frame_overlap = (token_overlap * temporal).saturating_sub(frame_pre_padding);
        let (temporal_chunks, output_frames) = if latent_frames == 1 {
            (Vec::new(), 1)
        } else {
            let padded_tokens = latent_frames.checked_add(config.token_drop).ok_or_else(|| anyhow!("temporal token count overflow"))?;
            let pad_tokens = (tokens_per_chunk - padded_tokens % tokens_per_chunk) % tokens_per_chunk;
            let padded_latents = latent_frames.checked_add(pad_tokens).ok_or_else(|| anyhow!("padded latent count overflow"))?;
            let chunk_count = (padded_tokens + pad_tokens) / tokens_per_chunk - if config.token_drop > 0 { 1 } else { 0 };
            let intra_tail = config.clip_length % temporal;
            let mut pad_frames = 0usize;
            for k in 0..pad_tokens {
                pad_frames += if intra_tail != 0 && (latent_frames + k) % tokens_per_chunk == 0 { intra_tail } else { temporal };
            }
            let frames = chunk_count.checked_mul(tokens_per_chunk * temporal - frame_pre_padding)
                .and_then(|v| v.checked_add(frame_overlap)).and_then(|v| v.checked_sub(pad_frames))
                .ok_or_else(|| anyhow!("decoded frame count underflow/overflow"))?;
            let mut chunks = Vec::with_capacity(chunk_count);
            for index in 0..chunk_count {
                let start = index * tokens_per_chunk;
                let count = (tokens_per_chunk + token_overlap).min(padded_latents.saturating_sub(start));
                if count < tokens_per_chunk { return Err(anyhow!("temporal chunk is shorter than decoder patch window")); }
                chunks.push(VideoVaeTemporalChunk {
                    latent_start: start, latent_count: count,
                    keep_start: frame_pre_padding, keep_end: tokens_per_chunk * temporal,
                    overlap_start: tokens_per_chunk * temporal + frame_pre_padding,
                    overlap_end: count * temporal,
                });
            }
            (chunks, frames)
        };
        if output_frames == 0 { return Err(anyhow!("H3 decoder temporal geometry produced zero output frames")); }
        Ok(Self { latent_frames, latent_height, latent_width, output_frames, output_height, output_width,
            frame_pre_padding, frame_overlap, tokens_per_chunk, token_overlap, temporal_chunks, tiles })
    }
}

/// Decoder sequence metadata in the exact order used by WanGP: patch tokens,
/// four learned registers, then one all-zero class token. Register/class RoPE
/// positions are zero on all three axes.
#[derive(Clone, Debug, PartialEq)]
pub struct VideoVaeDecoderLayout {
    pub patch_count: usize,
    pub positions: Vec<VideoVaeRopePosition>,
}

impl VideoVaeDecoderLayout {
    pub fn new(frames: usize, height: usize, width: usize) -> Result<Self> {
        if frames == 0 || height == 0 || width == 0 {
            return Err(anyhow!("decoder grid dimensions must be nonzero"));
        }
        let patch_count = frames.checked_mul(height).and_then(|v| v.checked_mul(width))
            .ok_or_else(|| anyhow!("decoder patch count overflow"))?;
        let total = patch_count.checked_add(H3_VIDEO_DECODER_REGISTER_TOKENS + 1)
            .ok_or_else(|| anyhow!("decoder sequence length overflow"))?;
        let mut positions = Vec::with_capacity(total);
        for t in 0..frames {
            for h in 0..height {
                for w in 0..width {
                    positions.push(VideoVaeRopePosition::at(t, h, w, frames, height, width)?);
                }
            }
        }
        positions.resize(total, VideoVaeRopePosition { t: 0.0, h: 0.0, w: 0.0 });
        Ok(Self { patch_count, positions })
    }

    /// Build contiguous [sequence, 48] cosine/sine tables. WanGP concatenates
    /// 8 frequencies for each of t/h/w, then duplicates the 24 values for
    /// split-half RoPE across the first 48 of each 64-channel attention head.
    pub fn rotary_tables(&self, theta: f32) -> Result<(Vec<f32>, Vec<f32>)> {
        let width = H3_VIDEO_DECODER_ROPE_DIM;
        let mut cosine = vec![0.0; self.positions.len() * width];
        let mut sine = vec![0.0; self.positions.len() * width];
        for (token, position) in self.positions.iter().copied().enumerate() {
            let angles = position.angles(theta)?;
            for i in 0..24 {
                cosine[token * width + i] = angles.cos[i];
                cosine[token * width + 24 + i] = angles.cos[i];
                sine[token * width + i] = angles.sin[i];
                sine[token * width + 24 + i] = angles.sin[i];
            }
        }
        Ok((cosine, sine))
    }
}

impl VideoVaeRopePosition {
    /// WanGP center-of-cell coordinates normalized independently to [-1, 1).
    pub fn at(t: usize, h: usize, w: usize, frames: usize, height: usize, width: usize) -> Result<Self> {
        if frames == 0 || height == 0 || width == 0 || t >= frames || h >= height || w >= width {
            return Err(anyhow!("invalid H3 video RoPE grid coordinate"));
        }
        Ok(Self {
            t: 2.0 * ((t as f32 + 0.5) / frames as f32) - 1.0,
            h: 2.0 * ((h as f32 + 0.5) / height as f32) - 1.0,
            w: 2.0 * ((w as f32 + 0.5) / width as f32) - 1.0,
        })
    }

    /// 48 rotary channels: 8 frequencies per axis, theta=100, split-half RoPE.
    pub fn angles(self, theta: f32) -> Result<VideoVaeRopeAngles> {
        if !theta.is_finite() || theta <= 0.0 { return Err(anyhow!("RoPE theta must be finite and positive")); }
        let mut angles = [0.0f32; 24];
        for (axis, coordinate) in [self.t, self.h, self.w].iter().enumerate() {
            for frequency in 0..8 {
                angles[axis * 8 + frequency] = 2.0 * std::f32::consts::PI * coordinate / theta.powf(frequency as f32 / 8.0);
            }
        }
        let mut cos = [0.0f32; 24];
        let mut sin = [0.0f32; 24];
        for i in 0..24 { cos[i] = angles[i].cos(); sin[i] = angles[i].sin(); }
        Ok(VideoVaeRopeAngles { cos, sin })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tile_grid_matches_h3_256_64_geometry() {
        let grid = VideoVaeTileGrid::new(480, 832, 256, 64, 16).unwrap();
        assert_eq!((grid.row_count, grid.column_count), (3, 4));
        assert_eq!(grid.height_overlaps, vec![144, 144]);
        assert_eq!(grid.width_overlaps, vec![64, 64, 64]);
        assert_eq!(grid.rows[0].latent_height, 16);
        assert_eq!(grid.rows[0].latent_width, 16);
    }

    #[test]
    fn tile_grid_keeps_single_tile_dimensions() {
        let grid = VideoVaeTileGrid::new(240, 256, 256, 64, 16).unwrap();
        assert_eq!((grid.row_count, grid.column_count), (1, 1));
        assert_eq!((grid.rows[0].pixel_height, grid.rows[0].pixel_width), (240, 256));
    }

    #[test]
    fn temporal_plan_matches_h3_chunk_overlap() {
        let config = H3VisualVaeConfig {
            in_channels: 3, out_channels: 3, latent_channels: 24,
            block_out_channels: vec![128, 256, 256, 512, 512, 1024],
            layers_per_block: 2,
            spatial_downsample_factors: vec![2, 2, 2, 2, 1, 1],
            temporal_downsample_factors: vec![1, 2, 2, 1, 1, 1],
            norm_num_groups: 32, norm_eps: 1e-6, spatial_padding_mode: "reflect".to_owned(),
            decoder_num_layers: 36, decoder_num_attention_heads: 32, decoder_attention_head_dim: 64,
            decoder_num_register_tokens: 4, decoder_ffn_mult: 4,
            decoder_rope_theta: 100.0, decoder_rope_dim_ratio: 0.75, decoder_norm_eps: 1e-5,
            clip_length: 17, token_drop: 3,
            latents_mean: vec![0.0; 24], latents_std: vec![1.0; 24],
        };
        let plan = VideoVaeDecodePlan::new(&config, 12, 16, 16).unwrap();
        assert_eq!(plan.tokens_per_chunk, 5);
        assert_eq!(plan.token_overlap, 2);
        assert_eq!(plan.frame_pre_padding, 3);
        assert_eq!(plan.frame_overlap, 5);
        assert_eq!(plan.temporal_chunks.len(), 2);
        assert_eq!(plan.output_frames, 39);
        assert_eq!(plan.temporal_chunks[1].latent_start, 5);
        assert_eq!(plan.temporal_chunks[1].latent_count, 7);
    }

    #[test]
    fn decoder_layout_appends_four_registers_and_zero_class_token() {
        let layout = VideoVaeDecoderLayout::new(2, 2, 3).unwrap();
        assert_eq!(layout.patch_count, 12);
        assert_eq!(layout.positions.len(), 17);
        let first = layout.positions[0];
        assert!((first.t + 0.5).abs() < 1e-6);
        assert!((first.h + 0.5).abs() < 1e-6);
        assert!((first.w + 2.0/3.0).abs() < 1e-6);
        assert!(layout.positions[12..].iter().all(|p| *p == VideoVaeRopePosition { t: 0.0, h: 0.0, w: 0.0 }));
        let (cos, sin) = layout.rotary_tables(100.0).unwrap();
        assert_eq!(cos.len(), 17 * 48);
        assert_eq!(sin.len(), 17 * 48);
        for token in 0..17 {
            for i in 0..24 {
                assert_eq!(cos[token * 48 + i], cos[token * 48 + 24 + i]);
                assert_eq!(sin[token * 48 + i], sin[token * 48 + 24 + i]);
            }
        }
    }

    #[test]
    fn rotary_coordinates_use_cell_centers() {
        let p = VideoVaeRopePosition::at(0, 0, 0, 5, 16, 16).unwrap();
        assert!((p.t + 0.8).abs() < 1e-6);
        assert!((p.h + 0.9375).abs() < 1e-6);
        let a = p.angles(100.0).unwrap();
        assert_eq!(a.cos.len(), 24);
        assert_eq!(a.sin.len(), 24);
        assert!((a.cos[0] - (2.0 * std::f32::consts::PI * p.t).cos()).abs() < 1e-6);
    }
}

#[cfg(test)]
mod video_vae_latent_layout_tests {
    use super::*;

    #[test]
    fn h3_encoder_schema_and_temporal_chunk_plan_match_upstream_geometry() {
        let config = H3VisualVaeConfig {
            in_channels:3, out_channels:3, latent_channels:24,
            block_out_channels:vec![128,256,256,512,512,1024], layers_per_block:2,
            spatial_downsample_factors:vec![2,2,2,2,1,1],
            temporal_downsample_factors:vec![1,2,2,1,1,1],
            norm_num_groups:32, norm_eps:1e-6, spatial_padding_mode:"reflect".into(),
            decoder_num_layers:36, decoder_num_attention_heads:32, decoder_attention_head_dim:64,
            decoder_num_register_tokens:4, decoder_ffn_mult:4, decoder_rope_theta:100.0,
            decoder_rope_dim_ratio:0.75, decoder_norm_eps:1e-5, clip_length:17, token_drop:3,
            latents_mean:vec![0.0;24], latents_std:vec![1.0;24],
        };
        let requirements=encoder_tensor_requirements(&config).unwrap();
        assert!(requirements.iter().any(|r|r.name=="encoder.conv_in.weight"&&r.shape==vec![128,3,3,3,3]));
        assert!(requirements.iter().any(|r|r.name=="encoder.down.5.block.1.conv2.weight"&&r.shape==vec![1024,1024,3,3,3]));
        assert!(requirements.iter().any(|r|r.name=="quant_conv.weight"&&r.shape==vec![48,48,1,1,1]));
        let plan=plan_video_vae_encode(22,&config).unwrap();
        assert_eq!(plan.clips.len(),2);
        assert_eq!(plan.clips[0].source_frames,17);
        assert_eq!(plan.clips[1].source_frames,5);
        assert_eq!(plan.clips[1].padded_frames,17);
        assert_eq!(plan.latent_frames_before_drop,10);
        assert_eq!(plan.latent_frames,7);
    }

    #[test]
    fn denormalizes_video_latents_per_channel_before_vae_decode() {
        let mut config=crate::model::H3VisualVaeConfig {
            in_channels:3,out_channels:3,latent_channels:24,block_out_channels:vec![128,256,256,512,512,1024],layers_per_block:2,
            spatial_downsample_factors:vec![2,2,2,2,1,1],temporal_downsample_factors:vec![1,2,2,1,1,1],norm_num_groups:32,norm_eps:1e-6,
            spatial_padding_mode:"reflect".into(),decoder_num_layers:36,decoder_num_attention_heads:32,decoder_attention_head_dim:64,
            decoder_num_register_tokens:4,decoder_ffn_mult:4,decoder_rope_theta:100.0,decoder_rope_dim_ratio:0.75,decoder_norm_eps:1e-5,
            clip_length:17,token_drop:3,latents_mean:vec![0.0;24],latents_std:vec![1.0;24],
        };
        config.latents_mean[0]=2.0;config.latents_std[0]=3.0;
        config.latents_mean[1]=-1.0;config.latents_std[1]=0.5;
        let mut latent=vec![1.0f32;24];
        latent[1]=4.0;
        let decoded=denormalize_video_vae_latents(&latent,&config,1,1,1).unwrap();
        assert_eq!(decoded[0],5.0);
        assert_eq!(decoded[1],1.0);
        assert!(decoded[2..].iter().all(|v|*v==1.0));
    }

    #[test]
    fn packs_channel_first_latents_into_token_major_bf16() {
        let frames=1;let height=1;let width=2;
        let mut input=vec![0.0f32;24*frames*height*width];
        for c in 0..24 { input[c*2]=c as f32; input[c*2+1]=100.0+c as f32; }
        let packed=pack_video_vae_latent_channel_first(&input,frames,height,width).unwrap();
        assert_eq!(packed.len(),48);
        for c in 0..24 {
            assert_eq!(crate::dtype::bf16_to_f32(packed[c]),c as f32);
            assert_eq!(crate::dtype::bf16_to_f32(packed[24+c]),100.0+c as f32);
        }
    }

    #[test]
    fn rejects_nonfinite_or_wrong_sized_latent_tiles() {
        assert!(pack_video_vae_latent_channel_first(&[0.0;23],1,1,1).is_err());
        let mut input=vec![0.0f32;24];input[7]=f32::NAN;
        assert!(pack_video_vae_latent_channel_first(&input,1,1,1).is_err());
    }
}


#[cfg(test)]
mod video_vae_tile_stitch_tests {
    use super::*;

    #[test]
    fn stitches_overlapping_tiles_to_exact_canvas_size() {
        let grid=VideoVaeTileGrid::new(32,32,16,8,8).unwrap();
        assert_eq!((grid.row_count,grid.column_count),(3,3));
        let tiles=(0..9).map(|i|vec![(i+1) as f32;3*1*16*16]).collect::<Vec<_>>();
        let stitched=stitch_video_vae_tiles_f32(&tiles,&grid,1,32,32).unwrap();
        assert_eq!(stitched.len(),3*32*32);
        assert_eq!(stitched[0],1.0);
        assert!((stitched[(8*32)]-1.0).abs()<1e-6);
        assert!(stitch_video_vae_tiles_f32(&tiles[..8],&grid,1,32,32).is_err());
    }
}


#[cfg(test)]
mod video_vae_temporal_blend_tests {
    use super::*;

    #[test]
    fn temporal_overlap_uses_previous_tail_then_crossfades_linearly() {
        let previous=vec![10.0f32;3*2*1*1];
        let mut current=vec![20.0f32;3*3*1*1];
        blend_video_vae_temporal_overlap_f32(&previous,&mut current,3,2,1,1).unwrap();
        for channel in 0..3 {
            assert_eq!(current[channel*3],10.0);
            assert_eq!(current[channel*3+1],15.0);
            assert_eq!(current[channel*3+2],20.0);
        }
    }
}
