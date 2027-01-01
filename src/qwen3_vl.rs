//! Native CUDA execution of the 50-layer Qwen3-VL language stack used by MiniMax H3.
//! Tokenizer integration and memory-mapped token embedding lookup feed this module's
//! text-only path. Qwen3-VL visual token construction and image conditioning remain separate.
use anyhow::{anyhow,Context,Result};
use serde_json::Value;
use crate::{native_cuda::{DeviceElementType,DeviceTensor,NativeCuda},safetensors::MappedSafetensorsSet};

#[derive(Clone,Debug)]
pub(crate) struct Qwen3VlTextConfig{
 pub vocab_size:usize,pub hidden_size:usize,pub intermediate_size:usize,pub num_hidden_layers:usize,
 pub num_attention_heads:usize,pub num_key_value_heads:usize,pub head_dim:usize,
 pub rms_norm_eps:f32,pub rope_theta:f32,pub attention_bias:bool,
}
impl Qwen3VlTextConfig{
 pub fn from_json(source:&str)->Result<Self>{
  let root:Value=serde_json::from_str(source).context("parsing Qwen3-VL config")?;
  let t=root.get("text_config").unwrap_or(&root);
  let int=|key:&str|->Result<usize>{let v=t.get(key).and_then(Value::as_u64).ok_or_else(||anyhow!("Qwen3-VL config missing integer '{key}'"))?;usize::try_from(v).map_err(|_|anyhow!("Qwen3-VL '{key}' exceeds addressable range"))};
  let float=|key:&str,default:f32|->Result<f32>{let v=t.get(key).and_then(Value::as_f64).map(|x|x as f32).unwrap_or(default);if !v.is_finite()||v<=0.0{return Err(anyhow!("Qwen3-VL '{key}' must be finite and positive"));}Ok(v)};
  let vocab_size=int("vocab_size")?;let hidden_size=int("hidden_size")?;let num_attention_heads=int("num_attention_heads")?;
  let head_dim=t.get("head_dim").and_then(Value::as_u64).map(|v|v as usize).unwrap_or(hidden_size/num_attention_heads.max(1));
  let cfg=Self{vocab_size,hidden_size,intermediate_size:int("intermediate_size")?,num_hidden_layers:int("num_hidden_layers")?,num_attention_heads,num_key_value_heads:int("num_key_value_heads")?,head_dim,rms_norm_eps:float("rms_norm_eps",1e-6)?,rope_theta:float("rope_theta",1_000_000.0)?,attention_bias:t.get("attention_bias").and_then(Value::as_bool).unwrap_or(false)};
  cfg.validate()?;Ok(cfg)
 }
 pub fn validate(&self)->Result<()>{
  if self.hidden_size==0||self.intermediate_size==0||self.num_hidden_layers<50||self.num_attention_heads==0||self.num_key_value_heads==0||self.head_dim!=128||self.num_attention_heads%self.num_key_value_heads!=0||self.num_attention_heads.checked_mul(self.head_dim).is_none()||self.num_hidden_layers<50{return Err(anyhow!("unsupported Qwen3-VL text architecture: expected >=50 layers, head_dim 128, nonzero attention width and integral GQA groups"));}
  if self.attention_bias{return Err(anyhow!("Qwen3-VL attention_bias=true is not yet supported by the native layer loader"));}
  Ok(())
 }
}
enum LinearWeight{Bf16(DeviceTensor),Int8{weight:DeviceTensor,scale:DeviceTensor}}
impl LinearWeight{
 fn run(&self,cuda:&NativeCuda,input:&DeviceTensor,output:&DeviceTensor,rows:usize,inn:usize,outn:usize)->Result<()>{
  match self{Self::Bf16(w)=>cuda.run_linear_bf16(input,w,output,rows,inn,outn),Self::Int8{weight,scale}=>cuda.run_linear_int8_bf16(input,weight,scale,output,rows,inn,outn)}
 }
}
pub(crate) struct Qwen3VlLayerWeights{
 input_norm:DeviceTensor,q_norm:DeviceTensor,k_norm:DeviceTensor,post_norm:DeviceTensor,
 q:LinearWeight,k:LinearWeight,v:LinearWeight,o:LinearWeight,
 gate:LinearWeight,up:LinearWeight,down:LinearWeight,
}
fn unique(checkpoint:&MappedSafetensorsSet,suffix:&str)->Result<String>{Ok(checkpoint.find_unique_tensor_suffix(suffix)?.to_owned())}
fn load_norm(cuda:&NativeCuda,checkpoint:&MappedSafetensorsSet,suffix:&str,dim:usize,ordinal:i32)->Result<DeviceTensor>{
 let name=unique(checkpoint,suffix)?;let info=checkpoint.tensor_info(&name).unwrap();
 if info.dtype!="BF16"||info.shape!=vec![dim as u64]{return Err(anyhow!("Qwen norm '{name}' must be BF16 [{dim}], found {} {:?}",info.dtype,info.shape));}
 cuda.upload_bf16_tensor(checkpoint,&name,ordinal)
}
fn load_linear(cuda:&NativeCuda,checkpoint:&MappedSafetensorsSet,suffix:&str,outn:usize,inn:usize,ordinal:i32)->Result<LinearWeight>{
 let name=unique(checkpoint,suffix)?;let info=checkpoint.tensor_info(&name).unwrap();
 if info.shape!=vec![outn as u64,inn as u64]{return Err(anyhow!("Qwen linear '{name}' has shape {:?}; expected [{outn},{inn}]",info.shape));}
 match info.dtype.as_str(){
  "BF16"=>Ok(LinearWeight::Bf16(cuda.upload_bf16_tensor(checkpoint,&name,ordinal)?)),
  "I8"=>{
   let candidates=[format!("{name}._scale"),format!("{name}.scale"),format!("{name}_scale")];
   let scale_name=candidates.iter().find(|candidate|checkpoint.tensor_info(candidate).is_some()).cloned().or_else(||{
    [format!("{suffix}._scale"),format!("{suffix}.scale"),format!("{suffix}_scale")].iter().find_map(|s|checkpoint.find_unique_tensor_suffix(s).ok().map(str::to_owned))
   }).ok_or_else(||anyhow!("Quanto INT8 Qwen weight '{name}' has no associated FP32 scale tensor"))?;
   let scale_info=checkpoint.tensor_info(&scale_name).unwrap();
   let count=scale_info.shape.iter().try_fold(1usize,|n,d|n.checked_mul(*d as usize)).ok_or_else(||anyhow!("Qwen scale shape overflow"))?;
   if !(count==1||count==outn){return Err(anyhow!("Qwen INT8 scale '{scale_name}' must contain one scalar or one value per output row [{outn}], found {:?}",scale_info.shape));}
   let scale=match scale_info.dtype.as_str(){
    "F32"=>cuda.upload_f32_tensor(checkpoint,&scale_name,ordinal)?,
    "BF16"=>{let bytes=checkpoint.tensor_bytes(&scale_name)?;if bytes.len()!=count*2{return Err(anyhow!("Qwen BF16 scale '{scale_name}' payload size mismatch"));}let values=bytes.chunks_exact(2).map(|b|crate::dtype::bf16_to_f32(u16::from_le_bytes([b[0],b[1]]))).collect::<Vec<_>>();cuda.upload_f32_values(&values,scale_info.shape.clone(),ordinal,&scale_name)?},
    dtype=>return Err(anyhow!("unsupported Qwen INT8 scale dtype {dtype} for '{scale_name}'")),
   };
   Ok(LinearWeight::Int8{weight:cuda.upload_i8_tensor(checkpoint,&name,ordinal)?,scale})
  }
  dtype=>Err(anyhow!("unsupported Qwen projection dtype {dtype} for '{name}'; expected BF16 or Quanto I8")),
 }
}
pub(crate) fn load_qwen3_vl_layer(cuda:&NativeCuda,checkpoint:&MappedSafetensorsSet,cfg:&Qwen3VlTextConfig,layer:usize,ordinal:i32)->Result<Qwen3VlLayerWeights>{
 if layer>=50{return Err(anyhow!("H3 uses Qwen3-VL language layers 0..49"));}
 let base=format!("language_model.layers.{layer}");let hidden=cfg.hidden_size;let inner=cfg.num_attention_heads*cfg.head_dim;let kv=cfg.num_key_value_heads*cfg.head_dim;let ffn=cfg.intermediate_size;
 let get=|suffix:&str|format!("{base}.{suffix}");
 Ok(Qwen3VlLayerWeights{
  input_norm:load_norm(cuda,checkpoint,&get("input_layernorm.weight"),hidden,ordinal)?,
  q_norm:load_norm(cuda,checkpoint,&get("self_attn.q_norm.weight"),cfg.head_dim,ordinal)?,
  k_norm:load_norm(cuda,checkpoint,&get("self_attn.k_norm.weight"),cfg.head_dim,ordinal)?,
  post_norm:load_norm(cuda,checkpoint,&get("post_attention_layernorm.weight"),hidden,ordinal)?,
  q:load_linear(cuda,checkpoint,&get("self_attn.q_proj.weight"),inner,hidden,ordinal)?,
  k:load_linear(cuda,checkpoint,&get("self_attn.k_proj.weight"),kv,hidden,ordinal)?,
  v:load_linear(cuda,checkpoint,&get("self_attn.v_proj.weight"),kv,hidden,ordinal)?,
  o:load_linear(cuda,checkpoint,&get("self_attn.o_proj.weight"),hidden,inner,ordinal)?,
  gate:load_linear(cuda,checkpoint,&get("mlp.gate_proj.weight"),ffn,hidden,ordinal)?,
  up:load_linear(cuda,checkpoint,&get("mlp.up_proj.weight"),ffn,hidden,ordinal)?,
  down:load_linear(cuda,checkpoint,&get("mlp.down_proj.weight"),hidden,ffn,ordinal)?,
 })
}

pub(crate) fn embed_qwen_tokens(cuda:&NativeCuda,checkpoint:&MappedSafetensorsSet,cfg:&Qwen3VlTextConfig,token_ids:&[u32],ordinal:i32)->Result<DeviceTensor>{
 if token_ids.is_empty(){return Err(anyhow!("Qwen token sequence is empty"));}
 if token_ids.iter().any(|id|*id as usize>=cfg.vocab_size){return Err(anyhow!("Qwen token ID is outside vocabulary size {}",cfg.vocab_size));}
 let name=unique(checkpoint,"language_model.embed_tokens.weight")?;let info=checkpoint.tensor_info(&name).unwrap();
 if info.dtype!="BF16"||info.shape!=vec![cfg.vocab_size as u64,cfg.hidden_size as u64]{return Err(anyhow!("Qwen embedding table '{name}' must be BF16 [{},{}], found {} {:?}",cfg.vocab_size,cfg.hidden_size,info.dtype,info.shape));}
 let payload=checkpoint.tensor_bytes(&name)?;let row_bytes=cfg.hidden_size.checked_mul(2).ok_or_else(||anyhow!("Qwen embedding row size overflow"))?;
 let count=token_ids.len().checked_mul(cfg.hidden_size).ok_or_else(||anyhow!("Qwen embedding output size overflow"))?;let mut selected=Vec::with_capacity(count);
 for id in token_ids{let start=(*id as usize).checked_mul(row_bytes).ok_or_else(||anyhow!("Qwen embedding offset overflow"))?;let end=start.checked_add(row_bytes).ok_or_else(||anyhow!("Qwen embedding range overflow"))?;let row=payload.get(start..end).ok_or_else(||anyhow!("Qwen embedding row {id} extends beyond the mapped table"))?;for pair in row.chunks_exact(2){selected.push(u16::from_le_bytes([pair[0],pair[1]]));}}
 cuda.upload_bf16_values(&selected,vec![token_ids.len() as u64,cfg.hidden_size as u64],ordinal,"Qwen3-VL token embeddings")
}
pub(crate) fn run_h3_text_prompt(cuda:&NativeCuda,qwen_checkpoint:&MappedSafetensorsSet,qwen_cfg:&Qwen3VlTextConfig,h3_checkpoint:&MappedSafetensorsSet,h3_cfg:&crate::model::H3TransformerConfig,token_ids:&[u32],ordinal:i32)->Result<DeviceTensor>{
 let embeddings=embed_qwen_tokens(cuda,qwen_checkpoint,qwen_cfg,token_ids,ordinal)?;
 let qwen_states=run_qwen3_vl_text_layers(cuda,qwen_checkpoint,qwen_cfg,&embeddings,token_ids.len(),ordinal)?;
 let refiner=crate::token_refiner::load_token_refiner_weights(cuda,h3_checkpoint,h3_cfg,ordinal)?;
 crate::token_refiner::run_h3_text_conditioning(cuda,&refiner,&qwen_states,token_ids.len())
}
pub(crate) fn run_qwen3_vl_text_layers(cuda:&NativeCuda,checkpoint:&MappedSafetensorsSet,cfg:&Qwen3VlTextConfig,embeddings:&DeviceTensor,tokens:usize,ordinal:i32)->Result<DeviceTensor>{
 cfg.validate()?;if tokens==0||tokens>i32::MAX as usize||embeddings.element_type!=DeviceElementType::Bf16||embeddings.ordinal!=ordinal||embeddings.shape!=vec![tokens as u64,cfg.hidden_size as u64]{return Err(anyhow!("Qwen3-VL input embeddings must be BF16 [tokens,{}] on GPU {ordinal}",cfg.hidden_size));}
 let heads=cfg.num_attention_heads;let kv_heads=cfg.num_key_value_heads;let d=cfg.head_dim;let hidden=cfg.hidden_size;let ffn=cfg.intermediate_size;
 let mask_values=(0..tokens).flat_map(|q|(0..tokens).map(move|k|if k>q{-1.0e30f32}else{0.0})).collect::<Vec<_>>();
 let mask=cuda.upload_f32_values(&mask_values,vec![tokens as u64,tokens as u64],ordinal,"Qwen causal attention mask")?;
 let mut cos_values=Vec::with_capacity(tokens*d/2);let mut sin_values=Vec::with_capacity(tokens*d/2);
 for token in 0..tokens{for i in 0..d/2{let inv=cfg.rope_theta.powf(-2.0*i as f32/d as f32);let a=token as f32*inv;cos_values.push(a.cos());sin_values.push(a.sin());}}
 let cos=cuda.upload_f32_values(&cos_values,vec![tokens as u64,(d/2) as u64],ordinal,"Qwen RoPE cosine")?;
 let sin=cuda.upload_f32_values(&sin_values,vec![tokens as u64,(d/2) as u64],ordinal,"Qwen RoPE sine")?;
 let alloc=|shape:Vec<u64>,label:&str|cuda.allocate_device_tensor(shape,2,ordinal,label);
 let mut hidden_owned:Option<DeviceTensor>=None;
 for layer in 0..50{
  let hidden_state=hidden_owned.as_ref().unwrap_or(embeddings);
  let w=load_qwen3_vl_layer(cuda,checkpoint,cfg,layer,ordinal).with_context(||format!("loading Qwen3-VL layer {layer}"))?;
  let norm=alloc(vec![tokens as u64,hidden as u64],"Qwen input RMSNorm")?;cuda.run_rmsnorm_bf16(&hidden_state,&w.input_norm,&norm,tokens,hidden,cfg.rms_norm_eps)?;
  let q=alloc(vec![tokens as u64,inner_dim(heads,d) as u64],"Qwen Q projection")?;w.q.run(cuda,&norm,&q,tokens,hidden,heads*d)?;
  let k0=alloc(vec![tokens as u64,kv_heads as u64*d as u64],"Qwen K projection")?;w.k.run(cuda,&norm,&k0,tokens,hidden,kv_heads*d)?;
  let v0=alloc(vec![tokens as u64,kv_heads as u64*d as u64],"Qwen V projection")?;w.v.run(cuda,&norm,&v0,tokens,hidden,kv_heads*d)?;
  let qn=alloc(vec![tokens as u64,heads as u64*d as u64],"Qwen Q norm")?;cuda.run_rmsnorm_bf16(&q,&w.q_norm,&qn,tokens*heads,d,cfg.rms_norm_eps)?;
  let kn=alloc(vec![tokens as u64,kv_heads as u64*d as u64],"Qwen K norm")?;cuda.run_rmsnorm_bf16(&k0,&w.k_norm,&kn,tokens*kv_heads,d,cfg.rms_norm_eps)?;
  let qr=alloc(vec![tokens as u64,heads as u64*d as u64],"Qwen Q RoPE")?;cuda.run_rope_qwen_bf16(&qn,&cos,&sin,&qr,tokens,heads,d)?;
  let kr0=alloc(vec![tokens as u64,kv_heads as u64*d as u64],"Qwen K RoPE")?;cuda.run_rope_qwen_bf16(&kn,&cos,&sin,&kr0,tokens,kv_heads,d)?;
  let kr=alloc(vec![tokens as u64,heads as u64*d as u64],"Qwen repeated K")?;cuda.run_repeat_kv_bf16(&kr0,&kr,tokens,heads,kv_heads,d)?;
  let vr=alloc(vec![tokens as u64,heads as u64*d as u64],"Qwen repeated V")?;cuda.run_repeat_kv_bf16(&v0,&vr,tokens,heads,kv_heads,d)?;
  let attn=alloc(vec![tokens as u64,heads as u64*d as u64],"Qwen causal attention")?;cuda.run_attention_tiled_masked_bf16(&qr,&kr,&vr,Some(&mask),&attn,tokens,heads)?;
  let proj=alloc(vec![tokens as u64,hidden as u64],"Qwen attention output projection")?;w.o.run(cuda,&attn,&proj,tokens,heads*d,hidden)?;
  let residual=alloc(vec![tokens as u64,hidden as u64],"Qwen attention residual")?;cuda.run_residual_add_bf16(&hidden_state,&proj,&residual,tokens*hidden)?;
  let norm2=alloc(vec![tokens as u64,hidden as u64],"Qwen post-attention RMSNorm")?;cuda.run_rmsnorm_bf16(&residual,&w.post_norm,&norm2,tokens,hidden,cfg.rms_norm_eps)?;
  let gate=alloc(vec![tokens as u64,ffn as u64],"Qwen MLP gate")?;w.gate.run(cuda,&norm2,&gate,tokens,hidden,ffn)?;
  let up=alloc(vec![tokens as u64,ffn as u64],"Qwen MLP up")?;w.up.run(cuda,&norm2,&up,tokens,hidden,ffn)?;
  let activated=alloc(vec![tokens as u64,ffn as u64],"Qwen SwiGLU")?;cuda.run_swiglu_separate_bf16(&gate,&up,&activated,tokens,ffn)?;
  let down=alloc(vec![tokens as u64,hidden as u64],"Qwen MLP down")?;w.down.run(cuda,&activated,&down,tokens,ffn,hidden)?;
  let next=alloc(vec![tokens as u64,hidden as u64],"Qwen layer residual")?;cuda.run_residual_add_bf16(&residual,&down,&next,tokens*hidden)?;
  hidden_owned=Some(next);
 }
 hidden_owned.ok_or_else(||anyhow!("Qwen3-VL encoder produced no layer outputs"))
}
fn inner_dim(heads:usize,d:usize)->usize{heads*d}

#[cfg(test)]
mod tests{
 use super::*;
 #[test]
 fn parses_h3_qwen3_vl_32b_text_config(){
  let json=r#"{"text_config":{"vocab_size":151936,"hidden_size":5120,"intermediate_size":25600,"num_hidden_layers":64,"num_attention_heads":64,"num_key_value_heads":8,"head_dim":128,"rms_norm_eps":1e-6,"rope_theta":5000000.0,"attention_bias":false}}"#;
  let cfg=Qwen3VlTextConfig::from_json(json).unwrap();
  assert_eq!(cfg.vocab_size,151936);assert_eq!(cfg.hidden_size,5120);assert_eq!(cfg.intermediate_size,25600);
  assert_eq!(cfg.num_attention_heads,64);assert_eq!(cfg.num_key_value_heads,8);
  assert_eq!(cfg.head_dim,128);assert_eq!(cfg.num_hidden_layers,64);
 }
 #[test]
 fn rejects_qwen_config_with_non_h3_head_width(){
  let json=r#"{"text_config":{"hidden_size":4096,"intermediate_size":11008,"num_hidden_layers":32,"num_attention_heads":32,"num_key_value_heads":8,"head_dim":128}}"#;
  assert!(Qwen3VlTextConfig::from_json(json).is_err());
 }
}
