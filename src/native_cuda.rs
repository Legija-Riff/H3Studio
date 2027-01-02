use anyhow::{anyhow, Context, Result};
use libloading::Library;
use std::ffi::{c_char, c_void, CStr};
use std::sync::Arc;

#[cfg(windows)]
use std::os::windows::ffi::OsStrExt;

#[cfg(windows)]
#[link(name = "kernel32")]
extern "system" {
    fn SetDllDirectoryW(path: *const u16) -> i32;
    fn GetLastError() -> u32;
}

#[repr(C)]
struct DeviceInfo {
    name: [c_char; 256],
    compute_major: i32,
    compute_minor: i32,
    multiprocessor_count: i32,
    total_global_memory: usize,
    runtime_version: i32,
    driver_version: i32,
}

type GetDeviceCount = unsafe extern "C" fn(*mut i32) -> i32;
type GetDeviceInfo = unsafe extern "C" fn(i32, *mut DeviceInfo) -> i32;
type GetMemoryInfo = unsafe extern "C" fn(i32, *mut usize, *mut usize) -> i32;
type SelfTest = unsafe extern "C" fn(i32, *mut f32) -> i32;
type LastError = unsafe extern "C" fn() -> *const c_char;
type AbiVersion = unsafe extern "C" fn() -> u32;
type BufferCreate = unsafe extern "C" fn(i32, usize) -> *mut c_void;
type BufferUpload = unsafe extern "C" fn(*mut c_void, *const c_void, usize) -> i32;
type BufferDownload = unsafe extern "C" fn(*mut c_void, *mut c_void, usize) -> i32;
type BufferDestroy = unsafe extern "C" fn(*mut c_void) -> i32;
type SgemmF32 = unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void, i32, i32, i32) -> i32;
type Conv1dF32 = unsafe extern "C" fn(*mut c_void,*mut c_void,*mut c_void,*mut c_void,i32,i32,i32,i32,i32,i32,i32,i32)->i32;
type ConvTranspose1dF32 = unsafe extern "C" fn(*mut c_void,*mut c_void,*mut c_void,*mut c_void,i32,i32,i32,i32,i32,i32,i32,i32,i32)->i32;
type AliasfreeSnakeBetaF32 = unsafe extern "C" fn(*mut c_void,*mut c_void,*mut c_void,*mut c_void,*mut c_void,i32,i32,i32)->i32;
type AddScaledF32 = unsafe extern "C" fn(*mut c_void,*mut c_void,*mut c_void,usize,f32)->i32;
type ScaleF32 = unsafe extern "C" fn(*mut c_void,usize,f32)->i32;
type ClampF32 = unsafe extern "C" fn(*mut c_void,usize,f32,f32)->i32;
type GemmBf16 = unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void, i32, i32, i32) -> i32;
type LinearF32 = unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void, *mut c_void, i32, i32, i32) -> i32;
type LinearBf16 = unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void, i32, i32, i32) -> i32;
type LinearInt8Bf16 = unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void, *mut c_void, i32, i32, i32, i32) -> i32;
type LinearConvRotBf16 = unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void, *mut c_void, i32, i32, i32, i32) -> i32;
type RmsNormBf16 = unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void, i32, i32, f32) -> i32;
type AddBiasBf16 = unsafe extern "C" fn(*mut c_void, *mut c_void, i32, i32) -> i32;
type SwiGluBf16 = unsafe extern "C" fn(*mut c_void, *mut c_void, i32, i32) -> i32;
type SwiGluSeparateBf16 = unsafe extern "C" fn(*mut c_void,*mut c_void,*mut c_void,i32,i32)->i32;
type RepeatKvBf16 = unsafe extern "C" fn(*mut c_void,*mut c_void,i32,i32,i32)->i32;
type RopeQwenBf16 = unsafe extern "C" fn(*mut c_void,*mut c_void,*mut c_void,*mut c_void,i32,i32,i32)->i32;
type Rope3AxisBf16 = unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void, i32, i32, f32) -> i32;
type AttentionReferenceBf16 = unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void, *mut c_void, *mut c_void, i32, i32, f32) -> i32;
type AttentionTiledBf16 = unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void, *mut c_void, *mut c_void, i32, i32, f32) -> i32;
type AppendVideoDecoderRegistersBf16 = unsafe extern "C" fn(*mut c_void,*mut c_void,*mut c_void,i32,i32,i32)->i32;
type RmsNormF32WeightBf16 = unsafe extern "C" fn(*mut c_void,*mut c_void,*mut c_void,i32,i32,f32)->i32;
type SwiGluGateValueBf16 = unsafe extern "C" fn(*mut c_void,*mut c_void,i32,i32)->i32;
type LayerNormBf16 = unsafe extern "C" fn(*mut c_void,*mut c_void,*mut c_void,*mut c_void,i32,i32,f32)->i32;
type SplitQkvInterleavedHdBf16 = unsafe extern "C" fn(*mut c_void,*mut c_void,*mut c_void,*mut c_void,i32,i32,i32)->i32;
type RopeTablesBf16 = unsafe extern "C" fn(*mut c_void,*mut c_void,*mut c_void,*mut c_void,i32,i32,i32,i32)->i32;
type AttentionTiledHd64Bf16 = unsafe extern "C" fn(*mut c_void,*mut c_void,*mut c_void,*mut c_void,*mut c_void,i32,i32,f32)->i32;
type ScaledResidualBf16 = unsafe extern "C" fn(*mut c_void,*mut c_void,*mut c_void,*mut c_void,i32,i32)->i32;
type SplitQkvInterleavedBf16 = unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void, *mut c_void, i32, i32) -> i32;
type SplitQkvStackedBf16 = unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void, *mut c_void, i32, i32) -> i32;
type ResidualAddBf16 = unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void, i32) -> i32;
type TransformerBlockBf16 = unsafe extern "C" fn(*const TransformerBlockArgs) -> i32;
type AdalnTableF32 = unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void, *mut c_void, *mut c_void, *mut c_void, *mut c_void, *mut c_void, *mut c_void, *mut c_void, *mut c_void, i32, i32, i32, i32) -> i32;

#[repr(C)]
struct TransformerBlockArgs {
    hidden: *mut c_void,
    norm1_weight: *mut c_void,
    shift_msa: *mut c_void,
    scale_msa: *mut c_void,
    gate_msa: *mut c_void,
    q_weight: *mut c_void,
    k_weight: *mut c_void,
    v_weight: *mut c_void,
    q_weight_scale: *mut c_void,
    k_weight_scale: *mut c_void,
    v_weight_scale: *mut c_void,
    out_weight_scale: *mut c_void,
    ffn_in_weight_scale: *mut c_void,
    ffn_out_weight_scale: *mut c_void,
    convrot_mask: u32,
    q_norm_weight: *mut c_void,
    k_norm_weight: *mut c_void,
    positions: *mut c_void,
    out_weight: *mut c_void,
    norm2_weight: *mut c_void,
    shift_mlp: *mut c_void,
    scale_mlp: *mut c_void,
    gate_mlp: *mut c_void,
    ffn_in_weight: *mut c_void,
    ffn_out_weight: *mut c_void,
    output: *mut c_void,
    tokens: i32,
    hidden_size: i32,
    heads: i32,
    ffn_size: i32,
    epsilon: f32,
    rope_theta: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceElementType {
    Bf16,
    I8,
    F32,
    I32,
}

pub struct DeviceTensor {
    _library: Arc<Library>,
    handle: *mut c_void,
    destroy: BufferDestroy,
    pub bytes: usize,
    pub shape: Vec<u64>,
    pub ordinal: i32,
    pub element_type: DeviceElementType,
}

/// GPU-resident initial hidden states and position metadata for a packed H3 sequence.
/// Keep this object alive while calling the layerwise stack runner.
pub struct UploadedH3Sequence {
    pub hidden_a: DeviceTensor,
    pub hidden_b: DeviceTensor,
    pub positions: DeviceTensor,
    pub timesteps: Vec<f32>,
    pub modality_tags: Vec<i32>,
    pub scheduler_update_mask: Vec<bool>,
    pub tokens: usize,
    pub hidden_size: usize,
}

impl Drop for DeviceTensor {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { (self.destroy)(self.handle); }
            self.handle = std::ptr::null_mut();
        }
    }
}

/// Row layout used by fused QKV tensors in published H3 checkpoint formats.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OriginalQkvLayout {
    /// MiniMaxAI/H3 source shards: [head0 Q,K,V; head1 Q,K,V; ...].
    InterleavedPerHead,
    /// Published single-file exports: [all Q; all K; all V].
    Stacked,
}

/// Explicit checkpoint key mapping for one H3 transformer layer.
/// Names are supplied by the model-specific indexer; no checkpoint naming scheme is guessed.
/// `ffn_in_weight` must already be converted to Diffusers SwiGLU `[value; gate]` row order.
#[derive(Clone, Debug)]
pub struct TransformerBlockTensorNames {
    pub norm1_weight: String,
    pub q_weight: String,
    pub k_weight: String,
    pub v_weight: String,
    pub q_norm_weight: String,
    pub k_norm_weight: String,
    pub out_weight: String,
    pub norm2_weight: String,
    pub ffn_in_weight: String,
    pub ffn_out_weight: String,
    pub adaln_proj_weight: String,
    pub adaln_proj_bias: String,
}

/// BF16 weights for one resident H3 transformer block.
pub struct AdalnModulation {
    pub shift_msa: DeviceTensor,
    pub scale_msa: DeviceTensor,
    pub gate_msa: DeviceTensor,
    pub shift_mlp: DeviceTensor,
    pub scale_mlp: DeviceTensor,
    pub gate_mlp: DeviceTensor,
}

pub struct TransformerBlockWeights {
    pub(crate) norm1_weight: DeviceTensor,
    pub(crate) q_weight: DeviceTensor,
    pub(crate) k_weight: DeviceTensor,
    pub(crate) v_weight: DeviceTensor,
    pub(crate) q_weight_scale: Option<DeviceTensor>,
    pub(crate) k_weight_scale: Option<DeviceTensor>,
    pub(crate) v_weight_scale: Option<DeviceTensor>,
    pub(crate) out_weight_scale: Option<DeviceTensor>,
    pub(crate) ffn_in_weight_scale: Option<DeviceTensor>,
    pub(crate) ffn_out_weight_scale: Option<DeviceTensor>,
    pub(crate) convrot_mask: u32,
    pub(crate) q_norm_weight: DeviceTensor,
    pub(crate) k_norm_weight: DeviceTensor,
    pub(crate) out_weight: DeviceTensor,
    pub(crate) norm2_weight: DeviceTensor,
    pub(crate) ffn_in_weight: DeviceTensor,
    pub(crate) ffn_out_weight: DeviceTensor,
    pub(crate) adaln_proj_weight: DeviceTensor,
    pub(crate) adaln_proj_bias: DeviceTensor,
    pub adaln_rank: usize,
    pub hidden_size: usize,
    pub heads: usize,
    pub ffn_size: usize,
    pub total_bytes: usize,
    pub ordinal: i32,
}

fn split_original_qkv_projection_bytes(
    source: &[u8], hidden_size: usize, heads: usize, projection: usize,
    layout: OriginalQkvLayout, element_bytes: usize,
) -> Result<Vec<u8>> {
    if projection >= 3 || hidden_size == 0 || heads == 0 {
        return Err(anyhow!("invalid fused QKV split dimensions"));
    }
    if element_bytes == 0 { return Err(anyhow!("QKV element width cannot be zero")); }
    let row_bytes = hidden_size.checked_mul(element_bytes).ok_or_else(|| anyhow!("QKV row byte count overflow"))?;
    let inner = heads.checked_mul(128).ok_or_else(|| anyhow!("QKV inner dimension overflow"))?;
    let expected_source = inner.checked_mul(3).and_then(|n| n.checked_mul(row_bytes))
        .ok_or_else(|| anyhow!("fused QKV byte count overflow"))?;
    if source.len() != expected_source {
        return Err(anyhow!("fused QKV payload has {} bytes; expected {expected_source}", source.len()));
    }
    let projection_bytes = inner.checked_mul(row_bytes)
        .ok_or_else(|| anyhow!("QKV projection byte count overflow"))?;
    let mut converted = vec![0u8; projection_bytes];
    for head in 0..heads {
        for row in 0..128 {
            let source_row = match layout {
                OriginalQkvLayout::InterleavedPerHead => head * 3 * 128 + projection * 128 + row,
                OriginalQkvLayout::Stacked => projection * inner + head * 128 + row,
            };
            let destination_row = head * 128 + row;
            let source_start = source_row * row_bytes;
            let destination_start = destination_row * row_bytes;
            converted[destination_start..destination_start + row_bytes]
                .copy_from_slice(&source[source_start..source_start + row_bytes]);
        }
    }
    Ok(converted)
}

fn split_original_qkv_projection(source: &[u8], hidden_size: usize, heads: usize, projection: usize, layout: OriginalQkvLayout) -> Result<Vec<u8>> {
    split_original_qkv_projection_bytes(source, hidden_size, heads, projection, layout, 2)
}

fn reorder_original_swiglu_projection_bytes(source: &[u8], ffn_size: usize, hidden_size: usize, element_bytes: usize) -> Result<Vec<u8>> {
    let half_bytes = ffn_size.checked_mul(hidden_size).and_then(|n| n.checked_mul(element_bytes))
        .ok_or_else(|| anyhow!("FFN projection byte count overflow"))?;
    let expected = half_bytes.checked_mul(2).ok_or_else(|| anyhow!("FFN projection byte count overflow"))?;
    if source.len() != expected { return Err(anyhow!("fused FFN projection has {} bytes; expected {expected}", source.len())); }
    let mut converted = vec![0u8; expected];
    converted[..half_bytes].copy_from_slice(&source[half_bytes..]);
    converted[half_bytes..].copy_from_slice(&source[..half_bytes]);
    Ok(converted)
}

fn reorder_original_swiglu_projection(source: &[u8], ffn_size: usize, hidden_size: usize) -> Result<Vec<u8>> {
    reorder_original_swiglu_projection_bytes(source, ffn_size, hidden_size, 2)
}
/// Metadata-only preflight for a pruned original-format H3 block.
/// This deliberately performs no GPU allocation, so the complete stack can be
/// checked before the first layer mutates either caller-owned activation buffer.
fn validate_pruned_transformer_block_checkpoint(
    checkpoint: &crate::safetensors::MappedSafetensorsSet,
    layer_index: usize,
    hidden_size: usize,
    heads: usize,
    ffn_size: usize,
) -> Result<usize> {
    let inner = heads.checked_mul(128).ok_or_else(|| anyhow!("attention width overflow"))?;
    let suffix = format!("blocks.{layer_index}.norm1.weight");
    let norm1 = checkpoint.find_unique_tensor_suffix(&suffix)?;
    let prefix = norm1.strip_suffix(".norm1.weight")
        .ok_or_else(|| anyhow!("resolved layer norm1 key has an unexpected suffix"))?;
    let specs = [
        ("norm1", norm1.to_owned(), "BF16", vec![hidden_size as u64]),
        ("qkv", format!("{prefix}.attn.qkv_proj.weight"), "BF16", vec![(3 * inner) as u64, hidden_size as u64]),
        ("q_norm", format!("{prefix}.attn.q_norm.weight"), "BF16", vec![128]),
        ("k_norm", format!("{prefix}.attn.k_norm.weight"), "BF16", vec![128]),
        ("attention output", format!("{prefix}.attn.out_proj.weight"), "BF16", vec![hidden_size as u64, inner as u64]),
        ("norm2", format!("{prefix}.norm2.weight"), "BF16", vec![hidden_size as u64]),
        ("FFN input", format!("{prefix}.mlp.fc1.weight"), "BF16", vec![(2 * ffn_size) as u64, hidden_size as u64]),
        ("FFN output", format!("{prefix}.mlp.fc2.weight"), "BF16", vec![hidden_size as u64, ffn_size as u64]),
    ];
    for (role, name, dtype, shape) in specs {
        let info = checkpoint.tensor_info(&name)
            .ok_or_else(|| anyhow!("checkpoint is missing layer {layer_index} {role} tensor '{name}'"))?;
        if info.shape != shape {
            return Err(anyhow!("layer {layer_index} {role} tensor '{name}' has shape {:?}; expected {:?}", info.shape, shape));
        }
        let projection = matches!(role, "qkv" | "attention output" | "FFN input" | "FFN output");
        if info.dtype == dtype && dtype == "BF16" { continue; }
        if info.dtype != "I8" || !projection || !crate::convrot::is_wangp_int8_convrot(checkpoint.metadata()) {
            return Err(anyhow!("layer {layer_index} {role} tensor '{name}' has unsupported dtype {} for this H3 checkpoint", info.dtype));
        }
        let rows = shape[0] as usize;
        let scale_name = format!("{name}.weight_scale");
        let scale = checkpoint.tensor_info(&scale_name)
            .ok_or_else(|| anyhow!("INT8 layer {layer_index} {role} is missing scale '{scale_name}'"))?;
        let scale_count = scale.shape.iter().try_fold(1usize, |n, d| n.checked_mul(*d as usize))
            .ok_or_else(|| anyhow!("scale shape overflow for '{scale_name}'"))?;
        if scale.dtype != "F32" || scale_count != rows {
            return Err(anyhow!("INT8 scale '{scale_name}' must be F32 with exactly one value per output row"));
        }
        let quant_name = format!("{}.comfy_quant", name.strip_suffix(".weight").unwrap_or(&name));
        let quant = checkpoint.tensor_info(&quant_name)
            .ok_or_else(|| anyhow!("INT8 layer {layer_index} {role} is missing ConvRot descriptor '{quant_name}'"))?;
        if quant.dtype != "U8" {
            return Err(anyhow!("ConvRot descriptor '{quant_name}' must be U8"));
        }
        crate::convrot::group_size(shape[1] as usize)?;
    }
    let adaln_weight_name = format!("{prefix}.adaln_proj.linear.weight");
    let adaln_weight = checkpoint.tensor_info(&adaln_weight_name)
        .ok_or_else(|| anyhow!("checkpoint is missing layer {layer_index} pruned AdaLN weight '{adaln_weight_name}'"))?;
    let rank = adaln_weight.shape.get(1).copied().unwrap_or(0) as usize;
    let output_size = 18usize.checked_mul(hidden_size).ok_or_else(|| anyhow!("AdaLN output dimension overflow"))?;
    if adaln_weight.dtype != "F32" || adaln_weight.shape.len() != 2 ||
        adaln_weight.shape[0] != output_size as u64 || !(1..=64).contains(&rank) {
        return Err(anyhow!("layer {layer_index} AdaLN weight must be F32 [{output_size}, rank=1..64], found {} {:?}", adaln_weight.dtype, adaln_weight.shape));
    }
    let adaln_bias_name = format!("{prefix}.adaln_proj.linear.bias");
    let adaln_bias = checkpoint.tensor_info(&adaln_bias_name)
        .ok_or_else(|| anyhow!("checkpoint is missing layer {layer_index} pruned AdaLN bias '{adaln_bias_name}'"))?;
    if adaln_bias.dtype != "F32" || adaln_bias.shape != vec![output_size as u64] {
        return Err(anyhow!("layer {layer_index} AdaLN bias must be F32 [{output_size}], found {} {:?}", adaln_bias.dtype, adaln_bias.shape));
    }
    Ok(rank)
}

pub struct NativeCuda {
    _library: Arc<Library>,
    self_test: SelfTest,
    get_memory_info: GetMemoryInfo,
    last_error: LastError,
    buffer_create: BufferCreate,
    buffer_upload: BufferUpload,
    buffer_download: BufferDownload,
    buffer_destroy: BufferDestroy,
    sgemm_f32: SgemmF32,
    conv1d_f32: Conv1dF32,
    conv_transpose1d_f32: ConvTranspose1dF32,
    aliasfree_snake_beta_f32: AliasfreeSnakeBetaF32,
    add_scaled_f32: AddScaledF32,
    scale_f32: ScaleF32,
    clamp_f32: ClampF32,
    gemm_bf16: GemmBf16,
    linear_f32: LinearF32,
    linear_bf16: LinearBf16,
    linear_int8_bf16: LinearInt8Bf16,
    linear_convrot_bf16: LinearConvRotBf16,
    rmsnorm_bf16: RmsNormBf16,
    add_bias_bf16: AddBiasBf16,
    swiglu_bf16: SwiGluBf16,
    swiglu_separate_bf16: SwiGluSeparateBf16,
    repeat_kv_bf16: RepeatKvBf16,
    rope_qwen_bf16: RopeQwenBf16,
    rope_3axis_bf16: Rope3AxisBf16,
    attention_reference_bf16: AttentionReferenceBf16,
    attention_tiled_bf16: AttentionTiledBf16,
    append_video_decoder_registers_bf16: AppendVideoDecoderRegistersBf16,
    rmsnorm_bf16_f32weight: RmsNormF32WeightBf16,
    swiglu_gate_value_bf16: SwiGluGateValueBf16,
    layernorm_bf16: LayerNormBf16,
    split_qkv_interleaved_hd_bf16: SplitQkvInterleavedHdBf16,
    rope_tables_bf16: RopeTablesBf16,
    attention_tiled_hd64_bf16: AttentionTiledHd64Bf16,
    scaled_residual_bf16: ScaledResidualBf16,
    split_qkv_interleaved_bf16: SplitQkvInterleavedBf16,
    split_qkv_stacked_bf16: SplitQkvStackedBf16,
    residual_add_bf16: ResidualAddBf16,
    transformer_block_bf16: TransformerBlockBf16,
    adaln_table_f32: AdalnTableF32,
    device_count: i32,
    device_report: String,
}

impl NativeCuda {
    pub fn load() -> Result<Self> {
        let exe = std::env::current_exe().context("locating H3Studio executable")?;
        let root = exe.parent().context("executable has no parent directory")?;
        let candidates = [
            root.join("h3_cuda.dll"),
            root.join("runtime").join("h3_cuda.dll"),
            root.join("native").join("h3_cuda.dll"),
            root.join("bin").join("h3_cuda.dll"),
        ];
        let path = candidates.iter().find(|p| p.is_file()).cloned().ok_or_else(|| {
            anyhow!("h3_cuda.dll not found beside the application or in its runtime/native/bin folder")
        })?;
        #[cfg(windows)]
        {
            let dll_dir = path.parent().unwrap_or(root);
            let mut wide: Vec<u16> = dll_dir.as_os_str().encode_wide().collect();
            wide.push(0);
            // CUDA/cuBLAS dependencies must be searched beside the exact DLL loaded.
            let ok = unsafe { SetDllDirectoryW(wide.as_ptr()) };
            if ok == 0 {
                let code = unsafe { GetLastError() };
                return Err(anyhow!("Windows refused to register the CUDA DLL directory (error {code}): {}", dll_dir.display()));
            }
        }

        unsafe {
            let library = Arc::new(Library::new(&path).map_err(|error| {
                #[cfg(windows)]
                {
                    let code = unsafe { GetLastError() };
                    anyhow!("loading {} failed: {error}; Win32 error {code}. Check that cudart, cuBLAS and the MSVC runtime DLLs are present beside the executable.", path.display())
                }
                #[cfg(not(windows))]
                { anyhow!("loading {} failed: {error}", path.display()) }
            })?);
            let abi: AbiVersion = *library.get(b"h3_cuda_abi_version\0")?;
            let version = abi();
            if version != 0x0001_0018 {
                return Err(anyhow!("unsupported native CUDA ABI version 0x{version:08x}"));
            }
            let get_count: GetDeviceCount = *library.get(b"h3_cuda_get_device_count\0")?;
            let get_device_info: GetDeviceInfo = *library.get(b"h3_cuda_get_device_info\0")?;
            let get_memory_info: GetMemoryInfo = *library.get(b"h3_cuda_get_memory_info\0")?;
            let self_test: SelfTest = *library.get(b"h3_cuda_cublas_self_test\0")?;
            let last_error: LastError = *library.get(b"h3_cuda_last_error\0")?;
            let buffer_create: BufferCreate = *library.get(b"h3_cuda_buffer_create\0")?;
            let buffer_upload: BufferUpload = *library.get(b"h3_cuda_buffer_upload\0")?;
            let buffer_download: BufferDownload = *library.get(b"h3_cuda_buffer_download\0")?;
            let buffer_destroy: BufferDestroy = *library.get(b"h3_cuda_buffer_destroy\0")?;
            let sgemm_f32: SgemmF32 = *library.get(b"h3_cuda_sgemm_f32\0")?;
            let conv1d_f32: Conv1dF32 = *library.get(b"h3_cuda_conv1d_f32\0")?;
            let conv_transpose1d_f32: ConvTranspose1dF32 = *library.get(b"h3_cuda_conv_transpose1d_f32\0")?;
            let aliasfree_snake_beta_f32: AliasfreeSnakeBetaF32 = *library.get(b"h3_cuda_aliasfree_snake_beta_f32\0")?;
            let add_scaled_f32: AddScaledF32 = *library.get(b"h3_cuda_add_scaled_f32\0")?;
            let scale_f32: ScaleF32 = *library.get(b"h3_cuda_scale_f32\0")?;
            let clamp_f32: ClampF32 = *library.get(b"h3_cuda_clamp_f32\0")?;
            let gemm_bf16: GemmBf16 = *library.get(b"h3_cuda_gemm_bf16\0")?;
            let linear_f32: LinearF32 = *library.get(b"h3_cuda_linear_f32\0")?;
            let linear_bf16: LinearBf16 = *library.get(b"h3_cuda_linear_bf16\0")?;
            let linear_int8_bf16: LinearInt8Bf16 = *library.get(b"h3_cuda_linear_int8_bf16\0")?;
            let linear_convrot_bf16: LinearConvRotBf16 = *library.get(b"h3_cuda_linear_convrot_bf16\0")?;
            let rmsnorm_bf16: RmsNormBf16 = *library.get(b"h3_cuda_rmsnorm_bf16\0")?;
            let add_bias_bf16: AddBiasBf16 = *library.get(b"h3_cuda_add_bias_bf16\0")?;
            let swiglu_bf16: SwiGluBf16 = *library.get(b"h3_cuda_swiglu_bf16\0")?;
            let swiglu_separate_bf16: SwiGluSeparateBf16 = *library.get(b"h3_cuda_swiglu_separate_bf16\0")?;
            let repeat_kv_bf16: RepeatKvBf16 = *library.get(b"h3_cuda_repeat_kv_bf16\0")?;
            let rope_qwen_bf16: RopeQwenBf16 = *library.get(b"h3_cuda_rope_qwen_bf16\0")?;
            let rope_3axis_bf16: Rope3AxisBf16 = *library.get(b"h3_cuda_rope_3axis_bf16\0")?;
            let attention_reference_bf16: AttentionReferenceBf16 = *library.get(b"h3_cuda_attention_reference_bf16\0")?;
            let attention_tiled_bf16: AttentionTiledBf16 = *library.get(b"h3_cuda_attention_tiled_bf16\0")?;
            let append_video_decoder_registers_bf16: AppendVideoDecoderRegistersBf16 = *library.get(b"h3_cuda_append_video_decoder_registers_bf16\0")?;
            let rmsnorm_bf16_f32weight: RmsNormF32WeightBf16 = *library.get(b"h3_cuda_rmsnorm_bf16_f32weight\0")?;
            let swiglu_gate_value_bf16: SwiGluGateValueBf16 = *library.get(b"h3_cuda_swiglu_gate_value_bf16\0")?;
            let layernorm_bf16: LayerNormBf16 = *library.get(b"h3_cuda_layernorm_bf16\0")?;
            let split_qkv_interleaved_hd_bf16: SplitQkvInterleavedHdBf16 = *library.get(b"h3_cuda_split_qkv_interleaved_hd_bf16\0")?;
            let rope_tables_bf16: RopeTablesBf16 = *library.get(b"h3_cuda_rope_tables_bf16\0")?;
            let attention_tiled_hd64_bf16: AttentionTiledHd64Bf16 = *library.get(b"h3_cuda_attention_tiled_hd64_bf16\0")?;
            let scaled_residual_bf16: ScaledResidualBf16 = *library.get(b"h3_cuda_scaled_residual_bf16\0")?;
            let split_qkv_interleaved_bf16: SplitQkvInterleavedBf16 = *library.get(b"h3_cuda_split_qkv_interleaved_bf16\0")?;
            let split_qkv_stacked_bf16: SplitQkvStackedBf16 = *library.get(b"h3_cuda_split_qkv_stacked_bf16\0")?;
            let residual_add_bf16: ResidualAddBf16 = *library.get(b"h3_cuda_residual_add_bf16\0")?;
            let transformer_block_bf16: TransformerBlockBf16 = *library.get(b"h3_cuda_transformer_block_bf16\0")?;
            let adaln_table_f32: AdalnTableF32 = *library.get(b"h3_cuda_adaln_from_table_f32\0")?;

            let mut count = 0;
            let status = get_count(&mut count);
            if status != 0 {
                return Err(anyhow!("CUDA device enumeration failed ({status}): {}", read_error(last_error)));
            }
            if count == 0 {
                return Err(anyhow!("CUDA runtime loaded from {}, but the NVIDIA driver reported zero CUDA devices", path.display()));
            }
            let mut report = format!("Native CUDA runtime loaded from {}\nABI: 1.0.24\nDevices: {count}", path.display());
            for ordinal in 0..count {
                let mut info = std::mem::zeroed::<DeviceInfo>();
                let status = get_device_info(ordinal, &mut info);
                if status != 0 {
                    return Err(anyhow!("device {ordinal} query failed ({status}): {}", read_error(last_error)));
                }
                let name = CStr::from_ptr(info.name.as_ptr()).to_string_lossy();
                report.push_str(&format!(
                    "\n\nGPU {ordinal}: {name}\nCompute capability: {}.{}\nSMs: {}\nVRAM: {:.2} GiB\nCUDA runtime: {}.{}\nDriver API: {}.{}",
                    info.compute_major, info.compute_minor, info.multiprocessor_count,
                    info.total_global_memory as f64 / 1_073_741_824.0,
                    info.runtime_version / 1000, (info.runtime_version % 1000) / 10,
                    info.driver_version / 1000, (info.driver_version % 1000) / 10
                ));
            }

            Ok(Self {
                _library: library,
                self_test,
                get_memory_info,
                last_error,
                buffer_create,
                buffer_upload,
                buffer_download,
                buffer_destroy,
                sgemm_f32,
                conv1d_f32,
                conv_transpose1d_f32,
                aliasfree_snake_beta_f32,
                add_scaled_f32,
                scale_f32,
                clamp_f32,
                gemm_bf16,
                linear_f32,
                linear_bf16,
                linear_int8_bf16,
                linear_convrot_bf16,
                rmsnorm_bf16,
                add_bias_bf16,
                swiglu_bf16,
                swiglu_separate_bf16,
                repeat_kv_bf16,
                rope_qwen_bf16,
                rope_3axis_bf16,
                attention_reference_bf16,
                attention_tiled_bf16,
                append_video_decoder_registers_bf16,
                rmsnorm_bf16_f32weight,
                swiglu_gate_value_bf16,
                layernorm_bf16,
                split_qkv_interleaved_hd_bf16,
                rope_tables_bf16,
                attention_tiled_hd64_bf16,
                scaled_residual_bf16,
                split_qkv_interleaved_bf16,
                split_qkv_stacked_bf16,
                residual_add_bf16,
                transformer_block_bf16,
                adaln_table_f32,
                device_count: count,
                device_report: report,
            })
        }
    }

    pub fn memory_info(&self, ordinal: i32) -> Result<(usize, usize)> {
        let mut free_bytes = 0usize;
        let mut total_bytes = 0usize;
        let status = unsafe { (self.get_memory_info)(ordinal, &mut free_bytes, &mut total_bytes) };
        if status != 0 { return Err(anyhow!("CUDA memory query failed ({status}): {}", unsafe { read_error(self.last_error) })); }
        Ok((free_bytes, total_bytes))
    }

    fn upload_payload(&self, bytes: &[u8], shape: Vec<u64>, ordinal: i32, label: &str, element_type: DeviceElementType) -> Result<DeviceTensor> {
        if bytes.is_empty() { return Err(anyhow!("tensor {label} has an empty payload")); }
        let element_bytes = match element_type {
            DeviceElementType::Bf16 => 2usize,
            DeviceElementType::I8 => 1usize,
            DeviceElementType::F32 | DeviceElementType::I32 => 4usize,
        };
        let expected_bytes = shape.iter().try_fold(element_bytes, |size, &dimension| {
            size.checked_mul(usize::try_from(dimension).ok()?)
        }).ok_or_else(|| anyhow!("tensor {label} shape byte count overflows address space"))?;
        if bytes.len() != expected_bytes {
            return Err(anyhow!("tensor {label} payload has {} bytes; {:?} shape {:?} requires {expected_bytes}", bytes.len(), element_type, shape));
        }
        let (free_bytes, total_bytes) = self.memory_info(ordinal)?;
        const RESERVED_BYTES: usize = 256 * 1024 * 1024;
        let upload_budget = free_bytes.saturating_sub(RESERVED_BYTES);
        if bytes.len() > upload_budget {
            return Err(anyhow!("tensor {label} needs {:.2} GiB, but GPU {ordinal} has {:.2} GiB free; {:.0} MiB is reserved for runtime/workspace (total VRAM {:.2} GiB)", bytes.len() as f64 / 1_073_741_824.0, free_bytes as f64 / 1_073_741_824.0, RESERVED_BYTES as f64 / 1_048_576.0, total_bytes as f64 / 1_073_741_824.0));
        }
        let handle = unsafe { (self.buffer_create)(ordinal, bytes.len()) };
        if handle.is_null() {
            return Err(anyhow!("GPU allocation for tensor {label} ({} bytes) failed: {}", bytes.len(), unsafe { read_error(self.last_error) }));
        }
        let status = unsafe { (self.buffer_upload)(handle, bytes.as_ptr().cast(), bytes.len()) };
        if status != 0 {
            let error = unsafe { read_error(self.last_error) };
            unsafe { (self.buffer_destroy)(handle); }
            return Err(anyhow!("uploading tensor {label} to GPU failed ({status}): {error}"));
        }
        Ok(DeviceTensor {
            _library: Arc::clone(&self._library),
            handle,
            destroy: self.buffer_destroy,
            bytes: bytes.len(),
            shape,
            ordinal,
            element_type,
        })
    }

    /// Decodes a checkpoint weight to the BF16 matrix layout used by native H3 kernels.
    fn checkpoint_h3_weight_bf16(&self, checkpoint: &crate::safetensors::MappedSafetensorsSet, name: &str, expected: &[u64]) -> Result<Vec<u8>> {
        let info=checkpoint.tensor_info(name).ok_or_else(||anyhow!("missing H3 weight '{name}'"))?;
        if info.shape.as_slice()!=expected { return Err(anyhow!("H3 weight '{name}' shape {:?}; expected {:?}",info.shape,expected)); }
        match info.dtype.as_str() {
            "BF16"=>Ok(checkpoint.tensor_bytes(name)?.to_vec()),
            "I8"=>{
                if !crate::convrot::is_wangp_int8_convrot(checkpoint.metadata()) { return Err(anyhow!("INT8 weight '{name}' lacks WanGP int8_convrot/comfy_quant_v1 metadata")); }
                let sn=format!("{name}.weight_scale");
                let si=checkpoint.tensor_info(&sn).ok_or_else(||anyhow!("INT8 weight '{name}' is missing scale tensor '{sn}'"))?;
                let rows=expected[0] as usize; let cols=expected[1] as usize;
                let count=si.shape.iter().try_fold(1usize,|n,d|n.checked_mul(*d as usize)).ok_or_else(||anyhow!("scale shape overflow"))?;
                if si.dtype!="F32" || (count!=1 && count!=rows) { return Err(anyhow!("scale '{sn}' must be F32 scalar or one value per output row")); }
                let qn=format!("{}.comfy_quant",name.strip_suffix(".weight").unwrap_or(name));
                let qi=checkpoint.tensor_info(&qn).ok_or_else(||anyhow!("INT8 weight '{name}' is missing ConvRot descriptor '{qn}'"))?;
                if qi.dtype!="U8" { return Err(anyhow!("ConvRot descriptor '{qn}' must be U8")); }
                crate::convrot::decode_to_bf16(checkpoint.tensor_bytes(name)?,checkpoint.tensor_bytes(&sn)?,rows,cols,crate::convrot::group_size(cols)?)
            },
            d=>Err(anyhow!("unsupported H3 weight dtype {d} for '{name}'"))
        }
    }

    /// Uploads an in-memory BF16 tensor, used for timestep/modality conditioning and activations.
    pub fn upload_bf16_values(&self, values: &[u16], shape: Vec<u64>, ordinal: i32, label: &str) -> Result<DeviceTensor> {
        let expected_elements = shape.iter().try_fold(1usize, |count, &dimension| {
            count.checked_mul(usize::try_from(dimension).ok()?)
        }).ok_or_else(|| anyhow!("tensor {label} shape overflows address space"))?;
        if values.len() != expected_elements {
            return Err(anyhow!("tensor {label} has {} values; shape {:?} requires {expected_elements}", values.len(), shape));
        }
        let bytes = unsafe {
            std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), std::mem::size_of_val(values))
        };
        self.upload_payload(bytes, shape, ordinal, label, DeviceElementType::Bf16)
    }

    fn upload_f32_payload(&self, bytes: &[u8], shape: Vec<u64>, ordinal: i32, label: &str) -> Result<DeviceTensor> {
        self.upload_payload(bytes, shape, ordinal, label, DeviceElementType::F32)
    }


    pub fn upload_int8_tensor(&self, checkpoint: &crate::safetensors::MappedSafetensorsSet, name: &str, ordinal: i32) -> Result<DeviceTensor> {
        let info = checkpoint.tensor_info(name).with_context(|| format!("tensor {name} does not exist in the selected checkpoint"))?;
        if info.dtype != "I8" { return Err(anyhow!("tensor {name} must be I8, found {}", info.dtype)); }
        self.upload_payload(checkpoint.tensor_bytes(name)?, info.shape.clone(), ordinal, name, DeviceElementType::I8)
    }

    pub fn upload_convrot_scale(&self, checkpoint: &crate::safetensors::MappedSafetensorsSet, name: &str, ordinal: i32, rows: usize) -> Result<DeviceTensor> {
        let info = checkpoint.tensor_info(name).with_context(|| format!("tensor {name} does not exist in the selected checkpoint"))?;
        let count = info.shape.iter().try_fold(1usize, |n,d| n.checked_mul(*d as usize)).ok_or_else(|| anyhow!("scale shape overflow"))?;
        if info.dtype != "F32" || count != rows { return Err(anyhow!("ConvRot scale {name} must contain exactly {rows} FP32 row scales")); }
        self.upload_f32_payload(checkpoint.tensor_bytes(name)?, vec![rows as u64], ordinal, name)
    }

    pub fn linear_convrot_bf16(&self, input: &DeviceTensor, weight: &DeviceTensor, scale: &DeviceTensor, output: &DeviceTensor, rows: usize, in_features: usize, out_features: usize, group_size: usize) -> Result<()> {
        if input.element_type != DeviceElementType::Bf16 || weight.element_type != DeviceElementType::I8 ||
            scale.element_type != DeviceElementType::F32 || output.element_type != DeviceElementType::Bf16 {
            return Err(anyhow!("ConvRot linear requires BF16 input/output, INT8 weights and FP32 scales"));
        }
        let cv = |v: usize, label: &str| i32::try_from(v).map_err(|_| anyhow!("{label} exceeds native CUDA integer range"));
        let status = unsafe { (self.linear_convrot_bf16)(input.handle, weight.handle, scale.handle, output.handle,
            cv(rows,"rows")?, cv(in_features,"in_features")?, cv(out_features,"out_features")?, cv(group_size,"group_size")?) };
        if status != 0 { return Err(anyhow!("native ConvRot INT8 linear failed ({status}): {}", unsafe { read_error(self.last_error) })); }
        Ok(())
    }

    pub fn upload_i8_tensor(&self,checkpoint:&crate::safetensors::MappedSafetensorsSet,name:&str,ordinal:i32)->Result<DeviceTensor>{
        let info=checkpoint.tensor_info(name).with_context(||format!("tensor {name} does not exist in the selected checkpoint"))?;
        if info.dtype!="I8"{return Err(anyhow!("tensor {name} must be I8, found {}",info.dtype));}
        self.upload_payload(checkpoint.tensor_bytes(name)?,info.shape.clone(),ordinal,name,DeviceElementType::I8)
    }

    pub fn upload_f32_tensor(&self, checkpoint: &crate::safetensors::MappedSafetensorsSet, name: &str, ordinal: i32) -> Result<DeviceTensor> {
        let info = checkpoint.tensor_info(name).with_context(|| format!("tensor {name} does not exist in the selected checkpoint"))?;
        if info.dtype != "F32" {
            return Err(anyhow!("tensor {name} must be F32, found {}", info.dtype));
        }
        self.upload_f32_payload(checkpoint.tensor_bytes(name)?, info.shape.clone(), ordinal, name)
    }

    pub fn upload_f32_values(&self, values: &[f32], shape: Vec<u64>, ordinal: i32, label: &str) -> Result<DeviceTensor> {
        let expected_elements = shape.iter().try_fold(1usize, |count, &dimension| {
            count.checked_mul(usize::try_from(dimension).ok()?)
        }).ok_or_else(|| anyhow!("tensor {label} shape overflows address space"))?;
        if values.len() != expected_elements {
            return Err(anyhow!("tensor {label} has {} values; shape {:?} requires {expected_elements}", values.len(), shape));
        }
        let bytes = unsafe {
            std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), std::mem::size_of_val(values))
        };
        self.upload_f32_payload(bytes, shape, ordinal, label)
    }

    /// Converts finite FP32 values to BF16 on the CPU, then uploads the typed tensor.
    /// Used at the CPU scheduler boundary when a denoised latent must return to CUDA.
    pub fn upload_f32_as_bf16_values(
        &self,
        values: &[f32],
        shape: Vec<u64>,
        ordinal: i32,
        label: &str,
    ) -> Result<DeviceTensor> {
        if values.iter().any(|value| !value.is_finite()) {
            return Err(anyhow!("tensor {label} contains non-finite FP32 values"));
        }
        let converted = values.iter().map(|value| crate::dtype::f32_to_bf16(*value)).collect::<Vec<_>>();
        if converted.iter().any(|value| !crate::dtype::bf16_to_f32(*value).is_finite()) {
            return Err(anyhow!("tensor {label} overflows the finite BF16 range"));
        }
        self.upload_bf16_values(&converted, shape, ordinal, label)
    }

    /// Uploads an in-memory int32 tensor, used for H3 (t,h,w) position IDs.
    pub fn upload_i32_values(&self, values: &[i32], shape: Vec<u64>, ordinal: i32, label: &str) -> Result<DeviceTensor> {
        let expected_elements = shape.iter().try_fold(1usize, |count, &dimension| {
            count.checked_mul(usize::try_from(dimension).ok()?)
        }).ok_or_else(|| anyhow!("tensor {label} shape overflows address space"))?;
        if values.len() != expected_elements {
            return Err(anyhow!("tensor {label} has {} values; shape {:?} requires {expected_elements}", values.len(), shape));
        }
        let bytes = unsafe {
            std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), std::mem::size_of_val(values))
        };
        self.upload_payload(bytes, shape, ordinal, label, DeviceElementType::I32)
    }

    /// Allocates an uninitialized device tensor for native inference output.
    pub fn allocate_device_tensor(&self, shape: Vec<u64>, element_bytes: usize, ordinal: i32, label: &str) -> Result<DeviceTensor> {
        let element_type = match element_bytes {
            2 => DeviceElementType::Bf16,
            4 => DeviceElementType::F32,
            _ => return Err(anyhow!("unsupported device tensor element size {element_bytes} for {label}; expected BF16 (2) or FP32 (4)")),
        };
        if shape.is_empty() || shape.iter().any(|dimension| *dimension == 0) {
            return Err(anyhow!("allocation shape for {label} must contain only nonzero dimensions"));
        }
        let elements = shape.iter().try_fold(1usize, |count, &dimension| {
            count.checked_mul(usize::try_from(dimension).ok()?)
        }).ok_or_else(|| anyhow!("tensor {label} shape overflows address space"))?;
        let bytes = elements.checked_mul(element_bytes)
            .ok_or_else(|| anyhow!("tensor {label} allocation size overflows address space"))?;
        let (free_bytes, total_bytes) = self.memory_info(ordinal)?;
        const RESERVED_BYTES: usize = 512 * 1024 * 1024;
        if bytes > free_bytes.saturating_sub(RESERVED_BYTES) {
            return Err(anyhow!("tensor {label} needs {:.2} GiB; GPU {ordinal} has {:.2} GiB available after the 512 MiB reserve (free {:.2} GiB / total {:.2} GiB)", bytes as f64 / 1_073_741_824.0, free_bytes.saturating_sub(RESERVED_BYTES) as f64 / 1_073_741_824.0, free_bytes as f64 / 1_073_741_824.0, total_bytes as f64 / 1_073_741_824.0));
        }
        let handle = unsafe { (self.buffer_create)(ordinal, bytes) };
        if handle.is_null() {
            return Err(anyhow!("allocating tensor {label} on GPU {ordinal} failed: {}", unsafe { read_error(self.last_error) }));
        }
        Ok(DeviceTensor {
            _library: Arc::clone(&self._library),
            handle,
            destroy: self.buffer_destroy,
            bytes,
            shape,
            ordinal,
            element_type,
        })
    }

    /// Executes row-major BF16 linear projection: output = input @ weight.T.
    /// Shapes are input [rows,in], weight [out,in], output [rows,out].
    /// Executes row-major FP32 Linear: output = input @ weight.T + bias.
    /// Input is [rows,in], checkpoint weight is [out,in], bias is [out].
    pub fn run_linear_f32(
        &self, input: &DeviceTensor, weight: &DeviceTensor, bias: &DeviceTensor,
        output: &DeviceTensor, rows: usize, in_features: usize, out_features: usize,
    ) -> Result<()> {
        if rows == 0 || in_features == 0 || out_features == 0 ||
            rows > i32::MAX as usize || in_features > i32::MAX as usize || out_features > i32::MAX as usize {
            return Err(anyhow!("invalid FP32 linear dimensions"));
        }
        let input_shape = vec![rows as u64, in_features as u64];
        let weight_shape = vec![out_features as u64, in_features as u64];
        let bias_shape = vec![out_features as u64];
        let output_shape = vec![rows as u64, out_features as u64];
        let required_input = rows.checked_mul(in_features).and_then(|v| v.checked_mul(4)).ok_or_else(|| anyhow!("FP32 linear input size overflow"))?;
        let required_weight = out_features.checked_mul(in_features).and_then(|v| v.checked_mul(4)).ok_or_else(|| anyhow!("FP32 linear weight size overflow"))?;
        let required_bias = out_features.checked_mul(4).ok_or_else(|| anyhow!("FP32 linear bias size overflow"))?;
        let required_output = rows.checked_mul(out_features).and_then(|v| v.checked_mul(4)).ok_or_else(|| anyhow!("FP32 linear output size overflow"))?;
        for (label, tensor, shape, bytes) in [
            ("input", input, input_shape, required_input),
            ("weight", weight, weight_shape, required_weight),
            ("bias", bias, bias_shape, required_bias),
            ("output", output, output_shape, required_output),
        ] {
            if tensor.element_type != DeviceElementType::F32 || tensor.ordinal != input.ordinal ||
                tensor.shape != shape || tensor.bytes < bytes || tensor.handle.is_null() {
                return Err(anyhow!("FP32 linear {label} has an invalid device, dtype, shape, or capacity"));
            }
        }
        if input.handle == output.handle || weight.handle == output.handle || bias.handle == output.handle ||
            input.handle == weight.handle || input.handle == bias.handle || weight.handle == bias.handle {
            return Err(anyhow!("FP32 linear input, weight, bias, and output buffers must not alias"));
        }
        let status = unsafe { (self.linear_f32)(input.handle, weight.handle, bias.handle, output.handle,
            rows as i32, in_features as i32, out_features as i32) };
        if status != 0 {
            return Err(anyhow!("FP32 linear projection failed ({status}): {}", unsafe { read_error(self.last_error) }));
        }
        Ok(())
    }

    pub fn run_linear_int8_bf16(&self,input:&DeviceTensor,weight:&DeviceTensor,scale:&DeviceTensor,output:&DeviceTensor,rows:usize,in_features:usize,out_features:usize)->Result<()>{
        if rows==0||in_features==0||out_features==0||[rows,in_features,out_features].iter().any(|v|*v>i32::MAX as usize){return Err(anyhow!("invalid INT8 linear dimensions"));}
        let input_bytes=rows.checked_mul(in_features).and_then(|n|n.checked_mul(2)).ok_or_else(||anyhow!("INT8 linear input overflow"))?;
        let weight_bytes=out_features.checked_mul(in_features).ok_or_else(||anyhow!("INT8 linear weight overflow"))?;
        let output_bytes=rows.checked_mul(out_features).and_then(|n|n.checked_mul(2)).ok_or_else(||anyhow!("INT8 linear output overflow"))?;
        let scales=scale.shape.iter().try_fold(1usize,|n,d|n.checked_mul(*d as usize)).ok_or_else(||anyhow!("INT8 scale shape overflow"))?;
        if input.element_type!=DeviceElementType::Bf16||weight.element_type!=DeviceElementType::I8||scale.element_type!=DeviceElementType::F32||output.element_type!=DeviceElementType::Bf16||input.ordinal!=weight.ordinal||input.ordinal!=scale.ordinal||input.ordinal!=output.ordinal||input.shape!=vec![rows as u64,in_features as u64]||weight.shape!=vec![out_features as u64,in_features as u64]||output.shape!=vec![rows as u64,out_features as u64]||!(scales==1||scales==out_features)||input.bytes<input_bytes||weight.bytes<weight_bytes||scale.bytes<scales*4||output.bytes<output_bytes{return Err(anyhow!("INT8 linear input, weight, scale or output has invalid shape, dtype, device or capacity"));}
        let status=unsafe{(self.linear_int8_bf16)(input.handle,weight.handle,scale.handle,output.handle,rows as i32,in_features as i32,out_features as i32,scales as i32)};
        if status!=0{return Err(anyhow!("CUDA INT8 linear failed ({status}): {}",unsafe{read_error(self.last_error)}));}Ok(())
    }

    pub fn run_linear_bf16(
        &self,
        input: &DeviceTensor,
        weight: &DeviceTensor,
        output: &DeviceTensor,
        rows: usize,
        in_features: usize,
        out_features: usize,
    ) -> Result<()> {
        if rows == 0 || in_features == 0 || out_features == 0 ||
            rows > i32::MAX as usize || in_features > i32::MAX as usize || out_features > i32::MAX as usize {
            return Err(anyhow!("invalid BF16 linear dimensions"));
        }
        let input_shape = vec![rows as u64, in_features as u64];
        let weight_shape = vec![out_features as u64, in_features as u64];
        let output_shape = vec![rows as u64, out_features as u64];
        let required_input = rows.checked_mul(in_features).and_then(|n| n.checked_mul(2))
            .ok_or_else(|| anyhow!("BF16 linear input size overflow"))?;
        let required_weight = out_features.checked_mul(in_features).and_then(|n| n.checked_mul(2))
            .ok_or_else(|| anyhow!("BF16 linear weight size overflow"))?;
        let required_output = rows.checked_mul(out_features).and_then(|n| n.checked_mul(2))
            .ok_or_else(|| anyhow!("BF16 linear output size overflow"))?;
        for (label, tensor, shape, bytes) in [
            ("input", input, input_shape, required_input),
            ("weight", weight, weight_shape, required_weight),
            ("output", output, output_shape, required_output),
        ] {
            if tensor.element_type != DeviceElementType::Bf16 || tensor.ordinal != input.ordinal ||
                tensor.shape != shape || tensor.bytes < bytes || tensor.handle.is_null() {
                return Err(anyhow!("BF16 linear {label} has an invalid device, dtype, shape, or capacity"));
            }
        }
        if input.handle == output.handle || weight.handle == output.handle || input.handle == weight.handle {
            return Err(anyhow!("BF16 linear input, weight, and output buffers must not alias"));
        }
        let status = unsafe {
            (self.linear_bf16)(
                input.handle, weight.handle, output.handle,
                rows as i32, in_features as i32, out_features as i32,
            )
        };
        if status != 0 {
            return Err(anyhow!("BF16 linear projection failed ({status}): {}", unsafe { read_error(self.last_error) }));
        }
        Ok(())
    }

    /// Executes row-major FP32 GEMM: output = a @ b. Shapes are [m,k], [k,n], [m,n].
    pub fn run_sgemm_f32(
        &self,
        a: &DeviceTensor,
        b: &DeviceTensor,
        output: &DeviceTensor,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        if m == 0 || n == 0 || k == 0 ||
            m > i32::MAX as usize || n > i32::MAX as usize || k > i32::MAX as usize {
            return Err(anyhow!("invalid FP32 GEMM dimensions"));
        }
        let a_shape = vec![m as u64, k as u64];
        let b_shape = vec![k as u64, n as u64];
        let output_shape = vec![m as u64, n as u64];
        let required_a = m.checked_mul(k).and_then(|v| v.checked_mul(4))
            .ok_or_else(|| anyhow!("FP32 GEMM A size overflow"))?;
        let required_b = k.checked_mul(n).and_then(|v| v.checked_mul(4))
            .ok_or_else(|| anyhow!("FP32 GEMM B size overflow"))?;
        let required_output = m.checked_mul(n).and_then(|v| v.checked_mul(4))
            .ok_or_else(|| anyhow!("FP32 GEMM output size overflow"))?;
        for (label, tensor, shape, bytes) in [
            ("A", a, a_shape, required_a),
            ("B", b, b_shape, required_b),
            ("output", output, output_shape, required_output),
        ] {
            if tensor.element_type != DeviceElementType::F32 || tensor.ordinal != a.ordinal ||
                tensor.shape != shape || tensor.bytes < bytes || tensor.handle.is_null() {
                return Err(anyhow!("FP32 GEMM {label} has an invalid device, dtype, shape, or capacity"));
            }
        }
        if a.handle == output.handle || b.handle == output.handle || a.handle == b.handle {
            return Err(anyhow!("FP32 GEMM A, B, and output buffers must not alias"));
        }
        let status = unsafe { (self.sgemm_f32)(a.handle, b.handle, output.handle, m as i32, n as i32, k as i32) };
        if status != 0 {
            return Err(anyhow!("FP32 GEMM failed ({status}): {}", unsafe { read_error(self.last_error) }));
        }
        Ok(())
    }


    /// FP32 channel-first Conv1d using an im2col transform and cuBLAS.
    pub fn run_conv1d_f32(&self,input:&DeviceTensor,weight:&DeviceTensor,bias:Option<&DeviceTensor>,output:&DeviceTensor,batch:usize,in_channels:usize,out_channels:usize,input_length:usize,kernel_size:usize,stride:usize,padding:usize,dilation:usize)->Result<()> {
        let cv=|v:usize,n:&str|i32::try_from(v).map_err(|_|anyhow!("{n} exceeds CUDA integer range"));
        if [batch,in_channels,out_channels,input_length,kernel_size,stride,dilation].contains(&0){return Err(anyhow!("FP32 Conv1d dimensions must be nonzero"));}
        let effective=dilation.checked_mul(kernel_size-1).and_then(|v|v.checked_add(1)).ok_or_else(||anyhow!("Conv1d effective kernel overflow"))?;
        let out_len=input_length.checked_add(padding.checked_mul(2).ok_or_else(||anyhow!("Conv1d padding overflow"))?).and_then(|v|v.checked_sub(effective)).map(|v|v/stride+1).ok_or_else(||anyhow!("Conv1d output geometry is invalid"))?;
        if out_len==0{return Err(anyhow!("Conv1d output length is zero"));}
        let check=|t:&DeviceTensor,shape:&[u64],label:&str|->Result<()>{let bytes=shape.iter().try_fold(4usize,|n,d|n.checked_mul(*d as usize)).ok_or_else(||anyhow!("{label} size overflow"))?;if t.element_type!=DeviceElementType::F32||t.ordinal!=input.ordinal||t.shape!=shape||t.bytes<bytes{return Err(anyhow!("Conv1d {label} has invalid dtype, device, shape or capacity"));}Ok(())};
        check(input,&[batch as u64,in_channels as u64,input_length as u64],"input")?;check(weight,&[out_channels as u64,in_channels as u64,kernel_size as u64],"weight")?;check(output,&[batch as u64,out_channels as u64,out_len as u64],"output")?;if let Some(b)=bias{check(b,&[out_channels as u64],"bias")?;}
        let status=unsafe{(self.conv1d_f32)(input.handle,weight.handle,bias.map_or(std::ptr::null_mut(),|b|b.handle),output.handle,cv(batch,"batch")?,cv(in_channels,"in_channels")?,cv(out_channels,"out_channels")?,cv(input_length,"input_length")?,cv(kernel_size,"kernel_size")?,cv(stride,"stride")?,cv(padding,"padding")?,cv(dilation,"dilation")?)};
        if status!=0{return Err(anyhow!("CUDA FP32 Conv1d failed ({status}): {}",unsafe{read_error(self.last_error)}));}Ok(())
    }

    /// FP32 channel-first ConvTranspose1d with PyTorch weight layout [in,out,k].
    pub fn run_conv_transpose1d_f32(&self,input:&DeviceTensor,weight:&DeviceTensor,bias:Option<&DeviceTensor>,output:&DeviceTensor,batch:usize,in_channels:usize,out_channels:usize,input_length:usize,kernel_size:usize,stride:usize,padding:usize,dilation:usize,output_padding:usize)->Result<()> {
        let cv=|v:usize,n:&str|i32::try_from(v).map_err(|_|anyhow!("{n} exceeds CUDA integer range"));
        if [batch,in_channels,out_channels,input_length,kernel_size,stride,dilation].contains(&0)||output_padding>=stride{return Err(anyhow!("invalid FP32 ConvTranspose1d dimensions"));}
        let out_len=input_length.checked_sub(1).and_then(|v|v.checked_mul(stride)).and_then(|v|v.checked_sub(padding.checked_mul(2)?)).and_then(|v|v.checked_add(dilation.checked_mul(kernel_size-1)?)).and_then(|v|v.checked_add(output_padding+1)).ok_or_else(||anyhow!("ConvTranspose1d output geometry overflow"))?;
        let check=|t:&DeviceTensor,shape:&[u64],label:&str|->Result<()>{let bytes=shape.iter().try_fold(4usize,|n,d|n.checked_mul(*d as usize)).ok_or_else(||anyhow!("{label} size overflow"))?;if t.element_type!=DeviceElementType::F32||t.ordinal!=input.ordinal||t.shape!=shape||t.bytes<bytes{return Err(anyhow!("ConvTranspose1d {label} has invalid dtype, device, shape or capacity"));}Ok(())};
        check(input,&[batch as u64,in_channels as u64,input_length as u64],"input")?;check(weight,&[in_channels as u64,out_channels as u64,kernel_size as u64],"weight")?;check(output,&[batch as u64,out_channels as u64,out_len as u64],"output")?;if let Some(b)=bias{check(b,&[out_channels as u64],"bias")?;}
        let status=unsafe{(self.conv_transpose1d_f32)(input.handle,weight.handle,bias.map_or(std::ptr::null_mut(),|b|b.handle),output.handle,cv(batch,"batch")?,cv(in_channels,"in_channels")?,cv(out_channels,"out_channels")?,cv(input_length,"input_length")?,cv(kernel_size,"kernel_size")?,cv(stride,"stride")?,cv(padding,"padding")?,cv(dilation,"dilation")?,cv(output_padding,"output_padding")?)};
        if status!=0{return Err(anyhow!("CUDA FP32 ConvTranspose1d failed ({status}): {}",unsafe{read_error(self.last_error)}));}Ok(())
    }



    /// BigVGAN alias-free SnakeBeta (2x Kaiser-sinc upsample, SnakeBeta, 2x low-pass downsample).
    pub fn run_aliasfree_snake_beta_f32(&self,input:&DeviceTensor,alpha:&DeviceTensor,beta:&DeviceTensor,filter:&DeviceTensor,output:&DeviceTensor,batch:usize,channels:usize,length:usize)->Result<()> {
        if batch==0||channels==0||length==0||[input,alpha,beta,filter,output].iter().any(|t|t.element_type!=DeviceElementType::F32||t.ordinal!=input.ordinal){return Err(anyhow!("alias-free SnakeBeta requires nonempty FP32 tensors on one CUDA device"));}
        if input.shape!=vec![batch as u64,channels as u64,length as u64]||output.shape!=input.shape||alpha.shape!=vec![channels as u64]||beta.shape!=vec![channels as u64]||filter.shape!=vec![12]{return Err(anyhow!("alias-free SnakeBeta tensor shapes do not match [batch,channels,length], per-channel alpha/beta and 12-tap filter"));}
        let status=unsafe{(self.aliasfree_snake_beta_f32)(input.handle,alpha.handle,beta.handle,filter.handle,output.handle,i32::try_from(batch)?,i32::try_from(channels)?,i32::try_from(length)?)};
        if status!=0{return Err(anyhow!("CUDA alias-free SnakeBeta failed ({status}): {}",unsafe{read_error(self.last_error)}));}Ok(())
    }



    pub fn run_add_scaled_f32(&self,a:&DeviceTensor,b:&DeviceTensor,output:&DeviceTensor,elements:usize,scale:f32)->Result<()> {
        if elements==0||!scale.is_finite()||[a,b,output].iter().any(|t|t.element_type!=DeviceElementType::F32||t.ordinal!=a.ordinal||t.bytes<elements*4){return Err(anyhow!("invalid FP32 scaled-add tensors or dimensions"));}
        let status=unsafe{(self.add_scaled_f32)(a.handle,b.handle,output.handle,elements,scale)};
        if status!=0{return Err(anyhow!("CUDA FP32 scaled add failed ({status}): {}",unsafe{read_error(self.last_error)}));}Ok(())
    }
    pub fn run_scale_f32(&self,output:&DeviceTensor,elements:usize,scale:f32)->Result<()> {
        if output.element_type!=DeviceElementType::F32||elements==0||output.bytes<elements*4||!scale.is_finite(){return Err(anyhow!("invalid FP32 scale tensor or dimensions"));}
        let status=unsafe{(self.scale_f32)(output.handle,elements,scale)};
        if status!=0{return Err(anyhow!("CUDA FP32 scale failed ({status}): {}",unsafe{read_error(self.last_error)}));}Ok(())
    }
    pub fn run_clamp_f32(&self,output:&DeviceTensor,elements:usize,minimum:f32,maximum:f32)->Result<()> {
        if output.element_type!=DeviceElementType::F32||elements==0||output.bytes<elements*4||!minimum.is_finite()||!maximum.is_finite()||minimum>maximum{return Err(anyhow!("invalid FP32 clamp tensor or bounds"));}
        let status=unsafe{(self.clamp_f32)(output.handle,elements,minimum,maximum)};
        if status!=0{return Err(anyhow!("CUDA FP32 clamp failed ({status}): {}",unsafe{read_error(self.last_error)}));}Ok(())
    }


    pub fn download_f32_tensor(&self, tensor: &DeviceTensor) -> Result<Vec<f32>> {
        if tensor.element_type != DeviceElementType::F32 {
            return Err(anyhow!("cannot download {:?} device tensor as FP32", tensor.element_type));
        }
        if tensor.bytes % 4 != 0 { return Err(anyhow!("FP32 tensor byte size is not aligned")); }
        let mut values = vec![0.0f32; tensor.bytes / 4];
        let status = unsafe { (self.buffer_download)(tensor.handle, values.as_mut_ptr().cast(), tensor.bytes) };
        if status != 0 { return Err(anyhow!("downloading FP32 tensor from GPU {} failed ({status}): {}", tensor.ordinal, unsafe { read_error(self.last_error) })); }
        Ok(values)
    }

    /// GPU parity test for the pruned rank-N H3 AdaLN table projection and modality gather.
    pub fn pruned_adaln_table_test(&self) -> Result<String> {
        if self.device_count == 0 { return Err(anyhow!("no CUDA-capable GPU was found")); }
        const TOKENS: usize = 3;
        const HIDDEN: usize = 2;
        const RANK: usize = 2;
        const GRID: usize = 2;
        let table_values = [1.0f32, 2.0, 3.0, 4.0];
        let timestep_values = [0.0f32, 0.5, 1.0];
        let modality_values = [0i32, 1, 2];
        let mut weight_values = vec![0.0f32; 3 * 6 * HIDDEN * RANK];
        for row in 0..3 * 6 * HIDDEN {
            weight_values[row * RANK] = 1.0;
            weight_values[row * RANK + 1] = 0.25;
        }
        let bias_values = (0..3 * 6 * HIDDEN).map(|row| row as f32 * 0.01).collect::<Vec<_>>();
        let table = self.upload_f32_values(&table_values, vec![GRID as u64, RANK as u64], 0, "test AdaLN table")?;
        let timesteps = self.upload_f32_values(&timestep_values, vec![TOKENS as u64], 0, "test AdaLN timesteps")?;
        let tags = self.upload_i32_values(&modality_values, vec![TOKENS as u64], 0, "test AdaLN tags")?;
        let weight = self.upload_f32_values(&weight_values, vec![(3 * 6 * HIDDEN) as u64, RANK as u64], 0, "test AdaLN weight")?;
        let bias = self.upload_f32_values(&bias_values, vec![(3 * 6 * HIDDEN) as u64], 0, "test AdaLN bias")?;
        let shape = vec![TOKENS as u64, HIDDEN as u64];
        let shift_msa = self.allocate_device_tensor(shape.clone(), 4, 0, "test shift_msa")?;
        let scale_msa = self.allocate_device_tensor(shape.clone(), 4, 0, "test scale_msa")?;
        let gate_msa = self.allocate_device_tensor(shape.clone(), 2, 0, "test gate_msa")?;
        let shift_mlp = self.allocate_device_tensor(shape.clone(), 4, 0, "test shift_mlp")?;
        let scale_mlp = self.allocate_device_tensor(shape.clone(), 4, 0, "test scale_mlp")?;
        let gate_mlp = self.allocate_device_tensor(shape, 2, 0, "test gate_mlp")?;
        let status = unsafe {
            (self.adaln_table_f32)(
                table.handle, timesteps.handle, tags.handle, weight.handle, bias.handle,
                shift_msa.handle, scale_msa.handle, gate_msa.handle,
                shift_mlp.handle, scale_mlp.handle, gate_mlp.handle,
                TOKENS as i32, HIDDEN as i32, RANK as i32, GRID as i32,
            )
        };
        if status != 0 { return Err(anyhow!("pruned AdaLN CUDA test failed ({status}): {}", unsafe { read_error(self.last_error) })); }
        let actual = [
            self.download_f32_tensor(&shift_msa)?,
            self.download_f32_tensor(&scale_msa)?,
            self.download_bf16_tensor(&gate_msa)?.into_iter().map(|v| f32::from_bits((v as u32) << 16)).collect(),
            self.download_f32_tensor(&shift_mlp)?,
            self.download_f32_tensor(&scale_mlp)?,
            self.download_bf16_tensor(&gate_mlp)?.into_iter().map(|v| f32::from_bits((v as u32) << 16)).collect(),
        ];
        let mut max_error = 0.0f32;
        for token in 0..TOKENS {
            let position = timestep_values[token] * (GRID - 1) as f32;
            let lower = (position.floor() as usize).min(GRID - 2);
            let fraction = position - lower as f32;
            let coordinate0 = table_values[lower * RANK] + (table_values[(lower + 1) * RANK] - table_values[lower * RANK]) * fraction;
            let coordinate1 = table_values[lower * RANK + 1] + (table_values[(lower + 1) * RANK + 1] - table_values[lower * RANK + 1]) * fraction;
            for parameter in 0..6 {
                for column in 0..HIDDEN {
                    let row = (modality_values[token] as usize * 6 + parameter) * HIDDEN + column;
                    let expected = coordinate0 + 0.25 * coordinate1 + bias_values[row];
                    let index = token * HIDDEN + column;
                    max_error = max_error.max((actual[parameter][index] - expected).abs());
                }
            }
        }
        if max_error > 0.02 { return Err(anyhow!("pruned AdaLN table projection mismatch: max error {max_error:.6}")); }
        Ok(format!("PASS — pruned H3 AdaLN table interpolation, FP32 projection and modality gather; max error {max_error:.6}"))
    }

    pub fn run_add_bias_bf16(&self,output:&DeviceTensor,bias:&DeviceTensor,rows:usize,columns:usize)->Result<()>{
        if rows==0||columns==0||rows>i32::MAX as usize||columns>i32::MAX as usize{return Err(anyhow!("invalid BF16 bias dimensions"));}
        let out_bytes=rows.checked_mul(columns).and_then(|n|n.checked_mul(2)).ok_or_else(||anyhow!("BF16 bias output size overflow"))?;
        let bias_bytes=columns.checked_mul(2).ok_or_else(||anyhow!("BF16 bias size overflow"))?;
        if output.element_type!=DeviceElementType::Bf16||bias.element_type!=DeviceElementType::Bf16||output.ordinal!=bias.ordinal||output.bytes<out_bytes||bias.bytes<bias_bytes||output.handle.is_null()||bias.handle.is_null(){return Err(anyhow!("BF16 bias tensors have invalid dtype, device or capacity"));}
        let status=unsafe{(self.add_bias_bf16)(output.handle,bias.handle,rows as i32,columns as i32)};
        if status!=0{return Err(anyhow!("CUDA BF16 bias add failed ({status}): {}",unsafe{read_error(self.last_error)}));}Ok(())
    }

    pub fn run_rmsnorm_bf16(&self,input:&DeviceTensor,weight:&DeviceTensor,output:&DeviceTensor,rows:usize,columns:usize,epsilon:f32)->Result<()>{
        if rows==0||columns==0||rows>i32::MAX as usize||columns>i32::MAX as usize||!epsilon.is_finite()||epsilon<=0.0{return Err(anyhow!("invalid RMSNorm dimensions or epsilon"));}
        let bytes=rows.checked_mul(columns).and_then(|n|n.checked_mul(2)).ok_or_else(||anyhow!("RMSNorm size overflow"))?;
        for (name,x,need) in [("input",input,bytes),("weight",weight,columns*2),("output",output,bytes)]{if x.element_type!=DeviceElementType::Bf16||x.ordinal!=input.ordinal||x.bytes<need||x.handle.is_null(){return Err(anyhow!("RMSNorm {name} has invalid dtype, device or capacity"));}}
        let status=unsafe{(self.rmsnorm_bf16)(input.handle,weight.handle,output.handle,rows as i32,columns as i32,epsilon)};
        if status!=0{return Err(anyhow!("CUDA RMSNorm failed ({status}): {}",unsafe{read_error(self.last_error)}));}Ok(())
    }





    /// Append learned register tokens and the zero class token after decoder patch tokens.
    pub fn append_video_decoder_register_tokens_bf16(&self,patches:&DeviceTensor,registers:&DeviceTensor,output:&DeviceTensor,patch_tokens:usize,hidden:usize,register_tokens:usize)->Result<()>{
        if patch_tokens==0||hidden==0||register_tokens==0||[patch_tokens,hidden,register_tokens].iter().any(|v|*v>i32::MAX as usize){return Err(anyhow!("invalid video decoder suffix dimensions"));}
        let patch_bytes=patch_tokens.checked_mul(hidden).and_then(|n|n.checked_mul(2)).ok_or_else(||anyhow!("patch token buffer overflow"))?;
        let register_bytes=register_tokens.checked_mul(hidden).and_then(|n|n.checked_mul(2)).ok_or_else(||anyhow!("register token buffer overflow"))?;
        let output_bytes=(patch_tokens.checked_add(register_tokens).and_then(|n|n.checked_add(1)).and_then(|n|n.checked_mul(hidden)).and_then(|n|n.checked_mul(2))).ok_or_else(||anyhow!("decoder suffix output overflow"))?;
        for (name,x,need) in [("patches",patches,patch_bytes),("registers",registers,register_bytes),("output",output,output_bytes)]{if x.element_type!=DeviceElementType::Bf16||x.ordinal!=patches.ordinal||x.bytes<need||x.handle.is_null(){return Err(anyhow!("decoder suffix {name} has invalid dtype, device or capacity"));}}
        let status=unsafe{(self.append_video_decoder_registers_bf16)(patches.handle,registers.handle,output.handle,patch_tokens as i32,hidden as i32,register_tokens as i32)};
        if status!=0{return Err(anyhow!("CUDA video decoder suffix append failed ({status}): {}",unsafe{read_error(self.last_error)}));}Ok(())
    }

    pub fn run_rmsnorm_bf16_f32weight(&self,input:&DeviceTensor,weight:&DeviceTensor,output:&DeviceTensor,rows:usize,columns:usize,epsilon:f32)->Result<()>{
        if rows==0||columns==0||rows>i32::MAX as usize||columns>i32::MAX as usize||!epsilon.is_finite()||epsilon<=0.0{return Err(anyhow!("invalid RMSNorm dimensions or epsilon"));}
        let bytes=rows.checked_mul(columns).and_then(|n|n.checked_mul(2)).ok_or_else(||anyhow!("RMSNorm size overflow"))?;
        if input.element_type!=DeviceElementType::Bf16||weight.element_type!=DeviceElementType::F32||output.element_type!=DeviceElementType::Bf16||input.ordinal!=weight.ordinal||input.ordinal!=output.ordinal||input.bytes<bytes||weight.bytes<columns*4||output.bytes<bytes{return Err(anyhow!("F32-weight RMSNorm tensors have invalid dtype, device or capacity"));}
        let status=unsafe{(self.rmsnorm_bf16_f32weight)(input.handle,weight.handle,output.handle,rows as i32,columns as i32,epsilon)};
        if status!=0{return Err(anyhow!("CUDA F32-weight RMSNorm failed ({status}): {}",unsafe{read_error(self.last_error)}));}Ok(())
    }

    /// WanGP video-VAE SwiGLU packed layout is gate|value (unlike the H3 DiT's reordered value|gate layout).
    pub fn run_swiglu_gate_value_bf16(&self,input:&DeviceTensor,output:&DeviceTensor,rows:usize,columns:usize)->Result<()>{
        if rows==0||columns==0||rows>i32::MAX as usize||columns>i32::MAX as usize{return Err(anyhow!("invalid gate-value SwiGLU dimensions"));}
        let bytes=rows.checked_mul(columns).and_then(|n|n.checked_mul(2)).ok_or_else(||anyhow!("gate-value SwiGLU size overflow"))?;
        if input.element_type!=DeviceElementType::Bf16||output.element_type!=DeviceElementType::Bf16||input.ordinal!=output.ordinal||input.bytes<bytes*2||output.bytes<bytes||input.handle.is_null()||output.handle.is_null(){return Err(anyhow!("gate-value SwiGLU buffers have invalid dtype, device or capacity"));}
        let status=unsafe{(self.swiglu_gate_value_bf16)(input.handle,output.handle,rows as i32,columns as i32)};
        if status!=0{return Err(anyhow!("CUDA gate-value SwiGLU failed ({status}): {}",unsafe{read_error(self.last_error)}));}Ok(())
    }

    pub fn run_layernorm_bf16(&self,input:&DeviceTensor,weight:&DeviceTensor,bias:&DeviceTensor,output:&DeviceTensor,rows:usize,columns:usize,epsilon:f32)->Result<()>{
        if rows==0||columns==0||rows>i32::MAX as usize||columns>i32::MAX as usize||!epsilon.is_finite()||epsilon<=0.0{return Err(anyhow!("invalid LayerNorm dimensions or epsilon"));}
        let bytes=rows.checked_mul(columns).and_then(|n|n.checked_mul(2)).ok_or_else(||anyhow!("LayerNorm size overflow"))?;
        for (name,x,need) in [("input",input,bytes),("weight",weight,columns*4),("bias",bias,columns*4),("output",output,bytes)]{let expected=if name=="weight"||name=="bias"{DeviceElementType::F32}else{DeviceElementType::Bf16};if x.element_type!=expected||x.ordinal!=input.ordinal||x.bytes<need||x.handle.is_null(){return Err(anyhow!("LayerNorm {name} has invalid dtype, device or capacity"));}}
        let status=unsafe{(self.layernorm_bf16)(input.handle,weight.handle,bias.handle,output.handle,rows as i32,columns as i32,epsilon)};
        if status!=0{return Err(anyhow!("CUDA LayerNorm failed ({status}): {}",unsafe{read_error(self.last_error)}));}Ok(())
    }

    /// Split MiniMax-H3 video decoder's interleaved [token, head, QKV, 64] projection.
    pub fn split_qkv_interleaved_head_dim_bf16(&self,fused:&DeviceTensor,q:&DeviceTensor,k:&DeviceTensor,v:&DeviceTensor,tokens:usize,heads:usize,head_dim:usize)->Result<()>{
        if tokens==0||heads==0||head_dim==0||head_dim>128||tokens>i32::MAX as usize||heads>i32::MAX as usize||head_dim>i32::MAX as usize{return Err(anyhow!("invalid variable-width QKV dimensions"));}
        let bytes=tokens.checked_mul(heads).and_then(|n|n.checked_mul(head_dim)).and_then(|n|n.checked_mul(2)).ok_or_else(||anyhow!("variable-width QKV size overflow"))?;
        for (name,x,need) in [("fused",fused,bytes.checked_mul(3).ok_or_else(||anyhow!("fused QKV size overflow"))?),("Q",q,bytes),("K",k,bytes),("V",v,bytes)]{if x.element_type!=DeviceElementType::Bf16||x.ordinal!=fused.ordinal||x.bytes<need||x.handle.is_null(){return Err(anyhow!("variable-width QKV {name} has invalid dtype, device or capacity"));}}
        let status=unsafe{(self.split_qkv_interleaved_hd_bf16)(fused.handle,q.handle,k.handle,v.handle,tokens as i32,heads as i32,head_dim as i32)};
        if status!=0{return Err(anyhow!("CUDA variable-width QKV split failed ({status}): {}",unsafe{read_error(self.last_error)}));}Ok(())
    }
    /// Apply split-half RoPE tables to the first rotary_dim channels of each BF16 head.
    pub fn run_rope_tables_bf16(&self,input:&DeviceTensor,cosine:&DeviceTensor,sine:&DeviceTensor,output:&DeviceTensor,tokens:usize,heads:usize,head_dim:usize,rotary_dim:usize)->Result<()>{
        if tokens==0||heads==0||head_dim==0||rotary_dim==0||rotary_dim>head_dim||rotary_dim%2!=0||[tokens,heads,head_dim,rotary_dim].iter().any(|v|*v>i32::MAX as usize){return Err(anyhow!("invalid table RoPE dimensions"));}
        let bytes=tokens.checked_mul(heads).and_then(|n|n.checked_mul(head_dim)).and_then(|n|n.checked_mul(2)).ok_or_else(||anyhow!("RoPE tensor size overflow"))?;
        let table_bytes=tokens.checked_mul(rotary_dim).and_then(|n|n.checked_mul(4)).ok_or_else(||anyhow!("RoPE table size overflow"))?;
        for (name,x,need,kind) in [("input",input,bytes,DeviceElementType::Bf16),("output",output,bytes,DeviceElementType::Bf16),("cosine",cosine,table_bytes,DeviceElementType::F32),("sine",sine,table_bytes,DeviceElementType::F32)]{if x.element_type!=kind||x.ordinal!=input.ordinal||x.bytes<need||x.handle.is_null(){return Err(anyhow!("RoPE {name} has invalid dtype, device or capacity"));}}
        let status=unsafe{(self.rope_tables_bf16)(input.handle,cosine.handle,sine.handle,output.handle,tokens as i32,heads as i32,head_dim as i32,rotary_dim as i32)};
        if status!=0{return Err(anyhow!("CUDA table RoPE failed ({status}): {}",unsafe{read_error(self.last_error)}));}Ok(())
    }
    /// Full bidirectional self-attention for MiniMax-H3's 32 x 64 video decoder heads.
    pub fn run_attention_tiled_head_dim64_bf16(&self,q:&DeviceTensor,k:&DeviceTensor,v:&DeviceTensor,mask:Option<&DeviceTensor>,out:&DeviceTensor,tokens:usize,heads:usize)->Result<()>{
        if tokens==0||heads==0||tokens>i32::MAX as usize||heads>i32::MAX as usize||tokens.checked_mul(heads).is_none_or(|n|n>i32::MAX as usize){return Err(anyhow!("invalid head-dim-64 attention dimensions"));}
        let bytes=tokens.checked_mul(heads).and_then(|n|n.checked_mul(128)).ok_or_else(||anyhow!("head-dim-64 attention size overflow"))?;
        for (name,x) in [("Q",q),("K",k),("V",v),("output",out)]{if x.element_type!=DeviceElementType::Bf16||x.ordinal!=q.ordinal||x.bytes<bytes||x.handle.is_null(){return Err(anyhow!("head-dim-64 attention {name} has invalid dtype, device or capacity"));}}
        if let Some(m)=mask{let need=tokens.checked_mul(tokens).and_then(|n|n.checked_mul(4)).ok_or_else(||anyhow!("attention mask size overflow"))?;if m.element_type!=DeviceElementType::F32||m.ordinal!=q.ordinal||m.bytes<need||m.handle.is_null(){return Err(anyhow!("head-dim-64 attention mask has invalid dtype, device or capacity"));}}
        let mask_handle=mask.map_or(std::ptr::null_mut(),|m|m.handle);
        let status=unsafe{(self.attention_tiled_hd64_bf16)(q.handle,k.handle,v.handle,mask_handle,out.handle,tokens as i32,heads as i32,1.0f32/8.0f32)};
        if status!=0{return Err(anyhow!("CUDA head-dim-64 tiled attention failed ({status}): {}",unsafe{read_error(self.last_error)}));}Ok(())
    }
    /// Residual update: output = residual + update * per-channel_scale.
    pub fn run_scaled_residual_bf16(&self,residual:&DeviceTensor,update:&DeviceTensor,scale:&DeviceTensor,output:&DeviceTensor,tokens:usize,hidden:usize)->Result<()>{
        if tokens==0||hidden==0||tokens>i32::MAX as usize||hidden>i32::MAX as usize{return Err(anyhow!("invalid scaled residual dimensions"));}
        let bytes=tokens.checked_mul(hidden).and_then(|n|n.checked_mul(2)).ok_or_else(||anyhow!("scaled residual size overflow"))?;
        for (name,x,need) in [("residual",residual,bytes),("update",update,bytes),("scale",scale,hidden*4),("output",output,bytes)]{let expected=if name=="scale"{DeviceElementType::F32}else{DeviceElementType::Bf16};if x.element_type!=expected||x.ordinal!=residual.ordinal||x.bytes<need||x.handle.is_null(){return Err(anyhow!("scaled residual {name} has invalid dtype, device or capacity"));}}
        let status=unsafe{(self.scaled_residual_bf16)(residual.handle,update.handle,scale.handle,output.handle,tokens as i32,hidden as i32)};
        if status!=0{return Err(anyhow!("CUDA scaled residual failed ({status}): {}",unsafe{read_error(self.last_error)}));}Ok(())
    }

    pub fn split_qkv_interleaved_bf16(&self,fused:&DeviceTensor,q:&DeviceTensor,k:&DeviceTensor,v:&DeviceTensor,tokens:usize,heads:usize)->Result<()>{
        if tokens==0||heads==0||tokens>i32::MAX as usize||heads>i32::MAX as usize{return Err(anyhow!("invalid interleaved QKV dimensions"));}
        let bytes=tokens.checked_mul(heads).and_then(|n|n.checked_mul(256)).ok_or_else(||anyhow!("QKV size overflow"))?;
        for (name,x,need) in [("fused",fused,bytes*3),("Q",q,bytes),("K",k,bytes),("V",v,bytes)]{if x.element_type!=DeviceElementType::Bf16||x.ordinal!=fused.ordinal||x.bytes<need||x.handle.is_null(){return Err(anyhow!("QKV {name} has invalid dtype, device or capacity"));}}
        let status=unsafe{(self.split_qkv_interleaved_bf16)(fused.handle,q.handle,k.handle,v.handle,tokens as i32,heads as i32)};
        if status!=0{return Err(anyhow!("CUDA QKV split failed ({status}): {}",unsafe{read_error(self.last_error)}));}Ok(())
    }
    pub fn split_qkv_stacked_bf16(&self,fused:&DeviceTensor,q:&DeviceTensor,k:&DeviceTensor,v:&DeviceTensor,tokens:usize,heads:usize)->Result<()>{
        if tokens==0||heads==0||tokens>i32::MAX as usize||heads>i32::MAX as usize{return Err(anyhow!("invalid stacked QKV dimensions"));}
        let bytes=tokens.checked_mul(heads).and_then(|n|n.checked_mul(256)).ok_or_else(||anyhow!("QKV size overflow"))?;
        for (name,x,need) in [("fused",fused,bytes.checked_mul(3).ok_or_else(||anyhow!("fused QKV size overflow"))?),("Q",q,bytes),("K",k,bytes),("V",v,bytes)]{if x.element_type!=DeviceElementType::Bf16||x.ordinal!=fused.ordinal||x.bytes<need||x.handle.is_null(){return Err(anyhow!("stacked QKV {name} has invalid dtype, device or capacity"));}}
        let status=unsafe{(self.split_qkv_stacked_bf16)(fused.handle,q.handle,k.handle,v.handle,tokens as i32,heads as i32)};
        if status!=0{return Err(anyhow!("CUDA stacked QKV split failed ({status}): {}",unsafe{read_error(self.last_error)}));}Ok(())
    }
    pub fn run_attention_tiled_bf16(&self,q:&DeviceTensor,k:&DeviceTensor,v:&DeviceTensor,out:&DeviceTensor,tokens:usize,heads:usize)->Result<()>{
        self.run_attention_tiled_masked_bf16(q,k,v,None,out,tokens,heads)
    }
    pub fn run_attention_tiled_masked_bf16(&self,q:&DeviceTensor,k:&DeviceTensor,v:&DeviceTensor,mask:Option<&DeviceTensor>,out:&DeviceTensor,tokens:usize,heads:usize)->Result<()>{
        if tokens==0||heads==0||tokens>i32::MAX as usize||heads>i32::MAX as usize||tokens.checked_mul(heads).is_none_or(|n|n>i32::MAX as usize){return Err(anyhow!("invalid tiled attention dimensions"));}
        let bytes=tokens.checked_mul(heads).and_then(|n|n.checked_mul(256)).ok_or_else(||anyhow!("attention size overflow"))?;
        for (name,x) in [("Q",q),("K",k),("V",v),("output",out)]{if x.element_type!=DeviceElementType::Bf16||x.ordinal!=q.ordinal||x.bytes<bytes||x.handle.is_null(){return Err(anyhow!("attention {name} has invalid dtype, device or capacity"));}}
        if let Some(m)=mask{let need=tokens.checked_mul(tokens).and_then(|n|n.checked_mul(4)).ok_or_else(||anyhow!("attention mask size overflow"))?;if m.element_type!=DeviceElementType::F32||m.ordinal!=q.ordinal||m.bytes<need||m.handle.is_null(){return Err(anyhow!("attention mask has invalid dtype, device or capacity"));}}
        let mask_handle=mask.map_or(std::ptr::null_mut(),|m|m.handle);
        let status=unsafe{(self.attention_tiled_bf16)(q.handle,k.handle,v.handle,mask_handle,out.handle,tokens as i32,heads as i32,1.0f32/128.0f32.sqrt())};
        if status!=0{return Err(anyhow!("CUDA tiled attention failed ({status}): {}",unsafe{read_error(self.last_error)}));}Ok(())
    }
    pub fn run_swiglu_separate_bf16(&self,gate:&DeviceTensor,up:&DeviceTensor,output:&DeviceTensor,rows:usize,columns:usize)->Result<()>{
        if rows==0||columns==0||rows>i32::MAX as usize||columns>i32::MAX as usize{return Err(anyhow!("invalid separate SwiGLU dimensions"));}
        let bytes=rows.checked_mul(columns).and_then(|n|n.checked_mul(2)).ok_or_else(||anyhow!("SwiGLU size overflow"))?;
        for (name,t) in [("gate",gate),("up",up),("output",output)]{if t.element_type!=DeviceElementType::Bf16||t.ordinal!=gate.ordinal||t.bytes<bytes||t.handle.is_null(){return Err(anyhow!("SwiGLU {name} has invalid dtype, device or capacity"));}}
        let status=unsafe{(self.swiglu_separate_bf16)(gate.handle,up.handle,output.handle,rows as i32,columns as i32)};
        if status!=0{return Err(anyhow!("CUDA separate SwiGLU failed ({status}): {}",unsafe{read_error(self.last_error)}));}Ok(())
    }
    pub fn run_repeat_kv_bf16(&self,input:&DeviceTensor,output:&DeviceTensor,tokens:usize,heads:usize,kv_heads:usize,head_dim:usize)->Result<()>{
        if head_dim!=128||tokens==0||heads==0||kv_heads==0||heads%kv_heads!=0||[tokens,heads,kv_heads].iter().any(|v|*v>i32::MAX as usize){return Err(anyhow!("invalid repeat-KV dimensions"));}
        let ib=tokens.checked_mul(kv_heads).and_then(|n|n.checked_mul(head_dim)).and_then(|n|n.checked_mul(2)).ok_or_else(||anyhow!("repeat-KV input overflow"))?;
        let ob=tokens.checked_mul(heads).and_then(|n|n.checked_mul(head_dim)).and_then(|n|n.checked_mul(2)).ok_or_else(||anyhow!("repeat-KV output overflow"))?;
        if input.element_type!=DeviceElementType::Bf16||output.element_type!=DeviceElementType::Bf16||input.ordinal!=output.ordinal||input.bytes<ib||output.bytes<ob||input.handle==output.handle{return Err(anyhow!("repeat-KV tensors have invalid dtype, device or capacity"));}
        let status=unsafe{(self.repeat_kv_bf16)(input.handle,output.handle,tokens as i32,heads as i32,kv_heads as i32)};
        if status!=0{return Err(anyhow!("CUDA repeat-KV failed ({status}): {}",unsafe{read_error(self.last_error)}));}Ok(())
    }
    pub fn run_rope_qwen_bf16(&self,input:&DeviceTensor,cos:&DeviceTensor,sin:&DeviceTensor,output:&DeviceTensor,tokens:usize,heads:usize,head_dim:usize)->Result<()>{
        if tokens==0||heads==0||head_dim==0||head_dim%2!=0||[tokens,heads,head_dim].iter().any(|v|*v>i32::MAX as usize){return Err(anyhow!("invalid Qwen RoPE dimensions"));}
        let bytes=tokens.checked_mul(heads).and_then(|n|n.checked_mul(head_dim)).and_then(|n|n.checked_mul(2)).ok_or_else(||anyhow!("Qwen RoPE tensor overflow"))?;
        let cb=tokens.checked_mul(head_dim/2).and_then(|n|n.checked_mul(4)).ok_or_else(||anyhow!("Qwen RoPE table overflow"))?;
        if input.element_type!=DeviceElementType::Bf16||output.element_type!=DeviceElementType::Bf16||cos.element_type!=DeviceElementType::F32||sin.element_type!=DeviceElementType::F32||input.ordinal!=output.ordinal||input.ordinal!=cos.ordinal||input.ordinal!=sin.ordinal||input.bytes<bytes||output.bytes<bytes||cos.bytes<cb||sin.bytes<cb||input.handle==output.handle{return Err(anyhow!("Qwen RoPE tensors have invalid dtype, device or capacity"));}
        let status=unsafe{(self.rope_qwen_bf16)(input.handle,cos.handle,sin.handle,output.handle,tokens as i32,heads as i32,head_dim as i32)};
        if status!=0{return Err(anyhow!("CUDA Qwen RoPE failed ({status}): {}",unsafe{read_error(self.last_error)}));}Ok(())
    }

    pub fn run_swiglu_bf16(&self,input:&DeviceTensor,output:&DeviceTensor,rows:usize,columns:usize)->Result<()>{
        if rows==0||columns==0||rows>i32::MAX as usize||columns>i32::MAX as usize{return Err(anyhow!("invalid SwiGLU dimensions"));}
        let bytes=rows.checked_mul(columns).and_then(|n|n.checked_mul(2)).ok_or_else(||anyhow!("SwiGLU size overflow"))?;
        if input.element_type!=DeviceElementType::Bf16||output.element_type!=DeviceElementType::Bf16||input.ordinal!=output.ordinal||input.bytes<bytes*2||output.bytes<bytes{return Err(anyhow!("SwiGLU buffers have invalid dtype, device or capacity"));}
        let status=unsafe{(self.swiglu_bf16)(input.handle,output.handle,rows as i32,columns as i32)};
        if status!=0{return Err(anyhow!("CUDA SwiGLU failed ({status}): {}",unsafe{read_error(self.last_error)}));}Ok(())
    }
    pub fn run_residual_add_bf16(&self,a:&DeviceTensor,b:&DeviceTensor,out:&DeviceTensor,elements:usize)->Result<()>{
        if elements==0||elements>i32::MAX as usize{return Err(anyhow!("invalid residual size"));}
        let bytes=elements.checked_mul(2).ok_or_else(||anyhow!("residual size overflow"))?;
        for (name,x) in [("residual",a),("update",b),("output",out)]{if x.element_type!=DeviceElementType::Bf16||x.ordinal!=a.ordinal||x.bytes<bytes||x.handle.is_null(){return Err(anyhow!("residual {name} has invalid dtype, device or capacity"));}}
        let status=unsafe{(self.residual_add_bf16)(a.handle,b.handle,out.handle,elements as i32)};
        if status!=0{return Err(anyhow!("CUDA residual add failed ({status}): {}",unsafe{read_error(self.last_error)}));}Ok(())
    }

    pub fn download_bf16_tensor(&self, tensor: &DeviceTensor) -> Result<Vec<u16>> {
        if tensor.element_type != DeviceElementType::Bf16 {
            return Err(anyhow!("cannot download {:?} device tensor as BF16", tensor.element_type));
        }
        if tensor.bytes % 2 != 0 { return Err(anyhow!("BF16 tensor byte size is not aligned")); }
        let mut values = vec![0u16; tensor.bytes / 2];
        let status = unsafe { (self.buffer_download)(tensor.handle, values.as_mut_ptr().cast(), tensor.bytes) };
        if status != 0 { return Err(anyhow!("downloading BF16 tensor from GPU {} failed ({status}): {}", tensor.ordinal, unsafe { read_error(self.last_error) })); }
        Ok(values)
    }

    /// Downloads BF16 storage and expands it to FP32 for the reference CPU scheduler.
    pub fn download_bf16_as_f32(&self, tensor: &DeviceTensor) -> Result<Vec<f32>> {
        Ok(self.download_bf16_tensor(tensor)?
            .into_iter()
            .map(crate::dtype::bf16_to_f32)
            .collect())
    }


    /// Upload an F32/F16/BF16 checkpoint tensor as BF16. INT8 projections use their explicit quantized path.
    pub fn upload_bf16_compatible_tensor(&self, checkpoint:&crate::safetensors::MappedSafetensorsSet, name:&str, ordinal:i32)->Result<DeviceTensor>{
        let info=checkpoint.tensor_info(name).with_context(||format!("checkpoint tensor {name} is missing"))?;
        let shape=info.shape.clone();
        let dtype=info.dtype.clone();
        let bytes=checkpoint.tensor_bytes(name)?;
        match dtype.as_str(){
            "BF16"=>self.upload_payload(bytes,shape,ordinal,name,DeviceElementType::Bf16),
            "F32"=>{
                if bytes.len()%4!=0{return Err(anyhow!("F32 tensor {name} has a misaligned payload"));}
                let values=bytes.chunks_exact(4).map(|b|f32::from_le_bytes([b[0],b[1],b[2],b[3]])).map(crate::dtype::f32_to_bf16).collect::<Vec<_>>();
                self.upload_bf16_values(&values,shape,ordinal,name)
            }
            "F16"=>{
                if bytes.len()%2!=0{return Err(anyhow!("F16 tensor {name} has a misaligned payload"));}
                let values=bytes.chunks_exact(2).map(|b|crate::dtype::f16_to_f32(u16::from_le_bytes([b[0],b[1]]))).map(crate::dtype::f32_to_bf16).collect::<Vec<_>>();
                self.upload_bf16_values(&values,shape,ordinal,name)
            }
            other=>Err(anyhow!("tensor {name} has dtype {other}; BF16-compatible upload accepts F32, F16 or BF16 only"))
        }
    }

    pub fn upload_bf16_tensor(&self, checkpoint: &crate::safetensors::MappedSafetensorsSet, name: &str, ordinal: i32) -> Result<DeviceTensor> {
        let info = checkpoint.tensor_info(name).with_context(|| format!("tensor {name} does not exist in the selected checkpoint"))?;
        if info.dtype != "BF16" {
            return Err(anyhow!("tensor {name} has dtype {}; this upload path currently accepts BF16 tensors only", info.dtype));
        }
        self.upload_payload(checkpoint.tensor_bytes(name)?, info.shape.clone(), ordinal, name, DeviceElementType::Bf16)
    }

    /// Uploads validated packed modality projections and allocates the second ping-pong
    /// activation buffer. Text/video/audio encoders and their input projections remain
    /// separate upstream stages; this method only prepares their packed transformer input.
    pub fn upload_packed_h3_sequence(
        &self,
        packed: &crate::packing::PackedH3Sequence,
        ordinal: i32,
    ) -> Result<UploadedH3Sequence> {
        if packed.tokens == 0 || packed.tokens > 32768 ||
            packed.hidden_size == 0 || packed.hidden_size > 8192 {
            return Err(anyhow!("packed H3 sequence dimensions are outside the supported range"));
        }
        let hidden_elements = packed.tokens.checked_mul(packed.hidden_size)
            .ok_or_else(|| anyhow!("packed H3 hidden-state size overflow"))?;
        let position_elements = packed.tokens.checked_mul(3)
            .ok_or_else(|| anyhow!("packed H3 position size overflow"))?;
        if packed.hidden_bf16.len() != hidden_elements ||
            packed.timesteps.len() != packed.tokens ||
            packed.modality_tags.len() != packed.tokens ||
            packed.positions.len() != position_elements ||
            packed.scheduler_update_mask.len() != packed.tokens {
            return Err(anyhow!("packed H3 sequence metadata and payload lengths are inconsistent"));
        }
        if packed.timesteps.iter().any(|value| !value.is_finite() || !(0.0..=1.0).contains(value)) ||
            packed.modality_tags.iter().any(|tag| !(0..=2).contains(tag)) ||
            packed.positions.iter().any(|coordinate| !coordinate.is_finite()) ||
            packed.hidden_bf16.iter().any(|value| !f32::from_bits((*value as u32) << 16).is_finite()) {
            return Err(anyhow!("packed H3 sequence contains invalid timestep, modality, position, or hidden values"));
        }

        let hidden_shape = vec![packed.tokens as u64, packed.hidden_size as u64];
        let hidden_a = self.upload_bf16_values(
            &packed.hidden_bf16, hidden_shape.clone(), ordinal, "packed H3 hidden states",
        )?;
        let hidden_b = self.allocate_device_tensor(
            hidden_shape, 2, ordinal, "packed H3 ping-pong hidden buffer",
        )?;
        let positions = self.upload_f32_values(
            &packed.positions, vec![packed.tokens as u64, 3], ordinal, "packed H3 positions",
        )?;
        Ok(UploadedH3Sequence {
            hidden_a,
            hidden_b,
            positions,
            timesteps: packed.timesteps.clone(),
            modality_tags: packed.modality_tags.clone(),
            scheduler_update_mask: packed.scheduler_update_mask.clone(),
            tokens: packed.tokens,
            hidden_size: packed.hidden_size,
        })
    }

    /// Loads the checkpoint-wide pruned AdaLN timestep table to the selected GPU.
    /// The table is stored as FP32 [grid, rank] and is shared by all transformer layers.
    pub fn load_pruned_adaln_table(
        &self,
        checkpoint: &crate::safetensors::MappedSafetensorsSet,
        ordinal: i32,
    ) -> Result<DeviceTensor> {
        let name = checkpoint.find_unique_tensor_suffix("adaln_t_table")?;
        let info = checkpoint.tensor_info(name)
            .ok_or_else(|| anyhow!("resolved pruned AdaLN table tensor '{name}' disappeared"))?;
        if info.dtype != "F32" || info.shape.len() != 2 ||
            !(2..=4097).contains(&info.shape[0]) || !(1..=64).contains(&info.shape[1]) {
            return Err(anyhow!("pruned AdaLN table '{name}' must be FP32 [grid=2..4097, rank=1..64], got {} {:?}", info.dtype, info.shape));
        }
        self.upload_f32_tensor(checkpoint, name, ordinal)
    }

    /// Loads one layer from the WanGP-style pruned MiniMax-H3 checkpoint layout.
    /// QKV is explicitly split according to the selected source layout, and the
    /// source [gate; value] FFN rows are reordered to native [value; gate].
    /// The per-layer AdaLN projection and shared FP32 timestep table are required.
    pub fn load_pruned_transformer_block_weights(
        &self,
        checkpoint: &crate::safetensors::MappedSafetensorsSet,
        layer_index: usize,
        ordinal: i32,
        hidden_size: usize,
        heads: usize,
        ffn_size: usize,
        qkv_layout: OriginalQkvLayout,
    ) -> Result<TransformerBlockWeights> {
        if hidden_size == 0 || hidden_size > 8192 || heads == 0 || heads > 56 || ffn_size == 0 || ffn_size > 14336 {
            return Err(anyhow!("invalid H3 transformer dimensions: hidden={hidden_size}, heads={heads}, ffn={ffn_size}"));
        }
        let inner = heads.checked_mul(128).ok_or_else(|| anyhow!("attention width overflow"))?;
        let layer_suffix = format!("blocks.{layer_index}.norm1.weight");
        let norm1_name = checkpoint.find_unique_tensor_suffix(&layer_suffix)?;
        let prefix = norm1_name.strip_suffix(".norm1.weight")
            .ok_or_else(|| anyhow!("resolved layer norm1 key has an unexpected suffix"))?;
        let names = [
            ("norm1_weight", norm1_name.to_owned(), vec![hidden_size as u64]),
            ("qkv_weight", format!("{prefix}.attn.qkv_proj.weight"), vec![(3 * inner) as u64, hidden_size as u64]),
            ("q_norm_weight", format!("{prefix}.attn.q_norm.weight"), vec![128]),
            ("k_norm_weight", format!("{prefix}.attn.k_norm.weight"), vec![128]),
            ("out_weight", format!("{prefix}.attn.out_proj.weight"), vec![hidden_size as u64, inner as u64]),
            ("norm2_weight", format!("{prefix}.norm2.weight"), vec![hidden_size as u64]),
            ("ffn_in_weight", format!("{prefix}.mlp.fc1.weight"), vec![(2 * ffn_size) as u64, hidden_size as u64]),
            ("ffn_out_weight", format!("{prefix}.mlp.fc2.weight"), vec![hidden_size as u64, ffn_size as u64]),
        ];
        let mut total_bytes = 0usize;
        for (role, name, expected_shape) in &names {
            let info = checkpoint.tensor_info(name)
                .ok_or_else(|| anyhow!("checkpoint is missing {role} tensor '{name}'"))?;
            if info.shape.as_slice() != expected_shape.as_slice() {
                return Err(anyhow!("{role} tensor '{name}' has shape {:?}; expected {:?}", info.shape, expected_shape));
            }
            let bytes = if info.dtype == "I8" {
                if !matches!(*role, "qkv_weight" | "out_weight" | "ffn_in_weight" | "ffn_out_weight")
                    || !crate::convrot::is_wangp_int8_convrot(checkpoint.metadata()) {
                    return Err(anyhow!("{role} tensor '{name}' uses unsupported INT8 storage"));
                }
                let rows = expected_shape[0] as usize;
                let scale_name = format!("{name}.weight_scale");
                let scale = checkpoint.tensor_info(&scale_name).ok_or_else(|| anyhow!("INT8 tensor '{name}' is missing '{scale_name}'"))?;
                let scale_count = scale.shape.iter().try_fold(1usize, |n, d| n.checked_mul(*d as usize))
                    .ok_or_else(|| anyhow!("scale shape overflow for '{scale_name}'"))?;
                if scale.dtype != "F32" || scale_count != rows { return Err(anyhow!("INT8 scale '{scale_name}' must contain one FP32 value per output row")); }
                let quant_name = format!("{}.comfy_quant", name.strip_suffix(".weight").unwrap_or(name));
                let quant = checkpoint.tensor_info(&quant_name).ok_or_else(|| anyhow!("INT8 tensor '{name}' is missing '{quant_name}'"))?;
                if quant.dtype != "U8" { return Err(anyhow!("ConvRot descriptor '{quant_name}' must be U8")); }
                let raw = usize::try_from(info.end - info.start).map_err(|_| anyhow!("INT8 weight '{name}' exceeds addressable memory"))?;
                let scale_bytes = usize::try_from(scale.end - scale.start).map_err(|_| anyhow!("INT8 scale '{scale_name}' exceeds addressable memory"))?;
                raw.checked_add(scale_bytes).ok_or_else(|| anyhow!("INT8 projection byte count overflow"))?
            } else {
                if info.dtype != "BF16" { return Err(anyhow!("{role} tensor '{name}' must be BF16 or tagged INT8 ConvRot, found {}", info.dtype)); }
                usize::try_from(info.end - info.start)
                    .map_err(|_| anyhow!("{role} tensor '{name}' exceeds addressable memory"))?
            };
            total_bytes = total_bytes.checked_add(bytes)
                .ok_or_else(|| anyhow!("transformer block weight byte count overflow"))?;
        }
        let adaln_output = 18usize.checked_mul(hidden_size).ok_or_else(|| anyhow!("AdaLN output dimension overflow"))?;
        let adaln_weight_name = format!("{prefix}.adaln_proj.linear.weight");
        let adaln_bias_name = format!("{prefix}.adaln_proj.linear.bias");
        let adaln_weight_info = checkpoint.tensor_info(&adaln_weight_name)
            .ok_or_else(|| anyhow!("checkpoint is missing pruned AdaLN weight '{adaln_weight_name}'"))?;
        let adaln_rank = adaln_weight_info.shape.get(1).copied().unwrap_or(0) as usize;
        if adaln_weight_info.dtype != "F32" || adaln_weight_info.shape.len() != 2 ||
            adaln_weight_info.shape[0] != adaln_output as u64 || !(1..=64).contains(&adaln_rank) {
            return Err(anyhow!("pruned AdaLN weight '{adaln_weight_name}' must be F32 [3*6*hidden, rank<=64], got {} {:?}", adaln_weight_info.dtype, adaln_weight_info.shape));
        }
        let adaln_bias_info = checkpoint.tensor_info(&adaln_bias_name)
            .ok_or_else(|| anyhow!("checkpoint is missing pruned AdaLN bias '{adaln_bias_name}'"))?;
        if adaln_bias_info.dtype != "F32" || adaln_bias_info.shape.as_slice() != [adaln_output as u64] {
            return Err(anyhow!("pruned AdaLN bias '{adaln_bias_name}' must be F32 [{}], got {} {:?}", adaln_output, adaln_bias_info.dtype, adaln_bias_info.shape));
        }
        for (label, info) in [("AdaLN projection", adaln_weight_info), ("AdaLN bias", adaln_bias_info)] {
            total_bytes = total_bytes.checked_add(usize::try_from(info.end - info.start)
                .map_err(|_| anyhow!("{label} exceeds addressable memory"))?)
                .ok_or_else(|| anyhow!("transformer block weight byte count overflow"))?;
        }
        let (free_bytes, total_vram) = self.memory_info(ordinal)?;
        const RESERVED_BYTES: usize = 512 * 1024 * 1024;
        let available = free_bytes.saturating_sub(RESERVED_BYTES);
        if total_bytes > available {
            return Err(anyhow!("one original H3 block needs {:.2} GiB of BF16 weights, but GPU {ordinal} has {:.2} GiB available after a 512 MiB reserve (free {:.2} GiB / total {:.2} GiB)", total_bytes as f64 / 1_073_741_824.0, available as f64 / 1_073_741_824.0, free_bytes as f64 / 1_073_741_824.0, total_vram as f64 / 1_073_741_824.0));
        }

        let norm1_data = self.checkpoint_h3_weight_bf16(checkpoint, &names[0].1, &names[0].2)?;
        let norm1_weight = self.upload_payload(&norm1_data, names[0].2.clone(), ordinal, &names[0].1, DeviceElementType::Bf16)?;
        let q_norm_weight = self.upload_bf16_tensor(checkpoint, &names[2].1, ordinal)?;
        let k_norm_weight = self.upload_bf16_tensor(checkpoint, &names[3].1, ordinal)?;
        let mut convrot_mask = 0u32;
        let (out_weight, out_weight_scale) = if checkpoint.tensor_info(&names[4].1).map(|x| x.dtype.as_str()) == Some("I8") {
            convrot_mask |= 8;
            (self.upload_int8_tensor(checkpoint, &names[4].1, ordinal)?,
             Some(self.upload_convrot_scale(checkpoint, &format!("{}.weight_scale", names[4].1), ordinal, hidden_size)?))
        } else {
            let data = self.checkpoint_h3_weight_bf16(checkpoint, &names[4].1, &names[4].2)?;
            (self.upload_payload(&data, names[4].2.clone(), ordinal, &names[4].1, DeviceElementType::Bf16)?, None)
        };
        let norm2_data = self.checkpoint_h3_weight_bf16(checkpoint, &names[5].1, &names[5].2)?;
        let norm2_weight = self.upload_payload(&norm2_data, names[5].2.clone(), ordinal, &names[5].1, DeviceElementType::Bf16)?;

        let qkv_info = checkpoint.tensor_info(&names[1].1).ok_or_else(|| anyhow!("QKV tensor disappeared"))?;
        let qkv_quantized = qkv_info.dtype == "I8";
        let effective_qkv_layout = if qkv_quantized && crate::convrot::is_wangp_int8_convrot(checkpoint.metadata()) { OriginalQkvLayout::Stacked } else { qkv_layout };
        let qkv_element_bytes = if qkv_quantized { 1 } else if qkv_info.dtype == "BF16" { 2 } else { return Err(anyhow!("unsupported QKV dtype {}", qkv_info.dtype)); };
        let qkv_raw = checkpoint.tensor_bytes(&names[1].1)?;
        let mut projections = Vec::with_capacity(3);
        let mut projection_scales = Vec::with_capacity(3);
        for projection in 0..3 {
            let converted = split_original_qkv_projection_bytes(qkv_raw, hidden_size, heads, projection, effective_qkv_layout, qkv_element_bytes)?;
            projections.push(self.upload_payload(&converted, vec![inner as u64, hidden_size as u64], ordinal,
                &format!("{}.attn.{}_proj.weight", prefix, ["q", "k", "v"][projection]),
                if qkv_quantized { DeviceElementType::I8 } else { DeviceElementType::Bf16 })?);
            if qkv_quantized {
                let scale_name = format!("{}.weight_scale", names[1].1);
                let scale_raw = checkpoint.tensor_bytes(&scale_name)?;
                if scale_raw.len() != 3 * inner * 4 { return Err(anyhow!("QKV scales must contain one FP32 value per projection row")); }
                let lo = projection * inner * 4;
                projection_scales.push(Some(self.upload_payload(&scale_raw[lo..lo + inner * 4], vec![inner as u64], ordinal,
                    &format!("{scale_name} projection {projection}"), DeviceElementType::F32)?));
            } else { projection_scales.push(None); }
        }
        let q_weight = projections.remove(0);
        let k_weight = projections.remove(0);
        let v_weight = projections.remove(0);
        let q_weight_scale = projection_scales.remove(0);
        let k_weight_scale = projection_scales.remove(0);
        let v_weight_scale = projection_scales.remove(0);
        if qkv_quantized { convrot_mask |= 1 | 2 | 4; }

        let ffn_info = checkpoint.tensor_info(&names[6].1).ok_or_else(|| anyhow!("FFN input tensor disappeared"))?;
        let ffn_quantized = ffn_info.dtype == "I8";
        let ffn_source = checkpoint.tensor_bytes(&names[6].1)?;
        let ffn_converted = reorder_original_swiglu_projection_bytes(ffn_source, ffn_size, hidden_size, if ffn_quantized { 1 } else { 2 })?;
        let ffn_in_weight = self.upload_payload(&ffn_converted, names[6].2.clone(), ordinal, &names[6].1,
            if ffn_quantized { DeviceElementType::I8 } else { DeviceElementType::Bf16 })?;
        let ffn_in_weight_scale = if ffn_quantized {
            convrot_mask |= 16;
            let raw = checkpoint.tensor_bytes(&format!("{}.weight_scale", names[6].1))?;
            if raw.len() != 2 * ffn_size * 4 { return Err(anyhow!("FFN input scales must contain one FP32 value per row")); }
            let half = ffn_size * 4;
            let mut reordered = Vec::with_capacity(raw.len());
            reordered.extend_from_slice(&raw[half..]); reordered.extend_from_slice(&raw[..half]);
            Some(self.upload_payload(&reordered, vec![(2 * ffn_size) as u64], ordinal, "FFN input row scales", DeviceElementType::F32)?)
        } else { None };
        let ffn_out_info = checkpoint.tensor_info(&names[7].1).ok_or_else(|| anyhow!("FFN output tensor disappeared"))?;
        let ffn_out_quantized = ffn_out_info.dtype == "I8";
        let ffn_out_weight = if ffn_out_quantized { convrot_mask |= 32; self.upload_int8_tensor(checkpoint, &names[7].1, ordinal)? }
            else { let raw = self.checkpoint_h3_weight_bf16(checkpoint, &names[7].1, &names[7].2)?;
                self.upload_payload(&raw, names[7].2.clone(), ordinal, &names[7].1, DeviceElementType::Bf16)? };
        let ffn_out_weight_scale = if ffn_out_quantized { Some(self.upload_convrot_scale(checkpoint, &format!("{}.weight_scale", names[7].1), ordinal, hidden_size)?) } else { None };
        let adaln_proj_weight = self.upload_f32_tensor(checkpoint, &adaln_weight_name, ordinal)?;
        let adaln_proj_bias = self.upload_f32_tensor(checkpoint, &adaln_bias_name, ordinal)?;

        Ok(TransformerBlockWeights {
            norm1_weight, q_weight, k_weight, v_weight, q_weight_scale, k_weight_scale, v_weight_scale,
            out_weight_scale, ffn_in_weight_scale, ffn_out_weight_scale, convrot_mask,
            q_norm_weight, k_norm_weight, out_weight, norm2_weight, ffn_in_weight, ffn_out_weight,
            adaln_proj_weight, adaln_proj_bias, adaln_rank,
            hidden_size, heads, ffn_size, total_bytes, ordinal,
        })
    }

    /// Applies a block's pruned AdaLN projection using reusable device-side timestep
    /// and modality tensors. The stack runner uses this to avoid re-uploading the same
    /// conditioning arrays for every transformer layer.
    fn generate_pruned_adaln_from_device(
        &self,
        weights: &TransformerBlockWeights,
        table: &DeviceTensor,
        timestep_tensor: &DeviceTensor,
        modality_tensor: &DeviceTensor,
        tokens: usize,
    ) -> Result<AdalnModulation> {
        if tokens == 0 || tokens > 32768 {
            return Err(anyhow!("pruned H3 AdaLN requires 1..32768 token rows"));
        }
        if table.element_type != DeviceElementType::F32 || table.ordinal != weights.ordinal ||
            table.shape.len() != 2 || table.shape[0] < 2 || table.shape[0] > 4097 ||
            table.shape[1] != weights.adaln_rank as u64 ||
            table.bytes < table.shape[0] as usize * table.shape[1] as usize * 4 ||
            table.handle.is_null() {
            return Err(anyhow!("pruned H3 AdaLN table must be a valid FP32 [grid, {}] tensor on GPU {}", weights.adaln_rank, weights.ordinal));
        }
        let expected_token_shape = vec![tokens as u64];
        for (label, tensor, expected_type) in [
            ("timestep", timestep_tensor, DeviceElementType::F32),
            ("modality", modality_tensor, DeviceElementType::I32),
        ] {
            if tensor.element_type != expected_type || tensor.ordinal != weights.ordinal ||
                tensor.shape != expected_token_shape || tensor.bytes < tokens * 4 ||
                tensor.handle.is_null() {
                return Err(anyhow!("H3 {label} tensor has an invalid device, dtype, shape, or capacity"));
            }
        }
        let adaln_output = weights.hidden_size.checked_mul(18)
            .ok_or_else(|| anyhow!("pruned AdaLN output dimension overflow"))?;
        let expected_weight_shape = vec![adaln_output as u64, weights.adaln_rank as u64];
        let expected_bias_shape = vec![adaln_output as u64];
        let expected_weight_bytes = adaln_output.checked_mul(weights.adaln_rank)
            .and_then(|elements| elements.checked_mul(4))
            .ok_or_else(|| anyhow!("pruned AdaLN weight byte count overflow"))?;
        let expected_bias_bytes = adaln_output.checked_mul(4)
            .ok_or_else(|| anyhow!("pruned AdaLN bias byte count overflow"))?;
        if weights.adaln_proj_weight.element_type != DeviceElementType::F32 ||
            weights.adaln_proj_bias.element_type != DeviceElementType::F32 ||
            weights.adaln_proj_weight.ordinal != weights.ordinal ||
            weights.adaln_proj_weight.shape != expected_weight_shape ||
            weights.adaln_proj_weight.bytes < expected_weight_bytes ||
            weights.adaln_proj_weight.handle.is_null() ||
            weights.adaln_proj_bias.ordinal != weights.ordinal ||
            weights.adaln_proj_bias.shape != expected_bias_shape ||
            weights.adaln_proj_bias.bytes < expected_bias_bytes ||
            weights.adaln_proj_bias.handle.is_null() {
            return Err(anyhow!("pruned H3 AdaLN projection weights have an invalid device, shape, or capacity"));
        }
        let output_shape = vec![tokens as u64, weights.hidden_size as u64];
        let shift_msa = self.allocate_device_tensor(output_shape.clone(), 4, weights.ordinal, "shift_msa")?;
        let scale_msa = self.allocate_device_tensor(output_shape.clone(), 4, weights.ordinal, "scale_msa")?;
        let gate_msa = self.allocate_device_tensor(output_shape.clone(), 2, weights.ordinal, "gate_msa")?;
        let shift_mlp = self.allocate_device_tensor(output_shape.clone(), 4, weights.ordinal, "shift_mlp")?;
        let scale_mlp = self.allocate_device_tensor(output_shape.clone(), 4, weights.ordinal, "scale_mlp")?;
        let gate_mlp = self.allocate_device_tensor(output_shape, 2, weights.ordinal, "gate_mlp")?;
        let status = unsafe {
            (self.adaln_table_f32)(
                table.handle, timestep_tensor.handle, modality_tensor.handle,
                weights.adaln_proj_weight.handle, weights.adaln_proj_bias.handle,
                shift_msa.handle, scale_msa.handle, gate_msa.handle,
                shift_mlp.handle, scale_mlp.handle, gate_mlp.handle,
                tokens as i32, weights.hidden_size as i32, weights.adaln_rank as i32,
                table.shape[0] as i32,
            )
        };
        if status != 0 {
            return Err(anyhow!("pruned H3 AdaLN projection failed ({status}): {}", unsafe { read_error(self.last_error) }));
        }
        Ok(AdalnModulation { shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp })
    }

    /// Builds per-token AdaLN tensors from host timestep and modality metadata.
    /// Use the packed stack runner to reuse their GPU uploads across all layers.
    pub fn generate_pruned_adaln(
        &self,
        weights: &TransformerBlockWeights,
        table: &DeviceTensor,
        timesteps: &[f32],
        modality_tags: &[i32],
    ) -> Result<AdalnModulation> {
        if timesteps.is_empty() || timesteps.len() != modality_tags.len() || timesteps.len() > 32768 {
            return Err(anyhow!("pruned H3 AdaLN requires matching timestep/tag arrays with 1..32768 rows"));
        }
        if timesteps.iter().any(|value| !value.is_finite() || !(0.0..=1.0).contains(value)) {
            return Err(anyhow!("pruned H3 AdaLN timesteps must be finite values in [0,1]"));
        }
        if modality_tags.iter().any(|tag| !(0..=2).contains(tag)) {
            return Err(anyhow!("H3 modality tags must be video=0, text=1, or audio=2"));
        }
        let tokens = timesteps.len();
        let timestep_tensor = self.upload_f32_values(timesteps, vec![tokens as u64], weights.ordinal, "H3 timesteps")?;
        let modality_tensor = self.upload_i32_values(modality_tags, vec![tokens as u64], weights.ordinal, "H3 modality tags")?;
        self.generate_pruned_adaln_from_device(weights, table, &timestep_tensor, &modality_tensor, tokens)
    }

    /// Runs a pruned H3 block end-to-end, including table interpolation and AdaLN projection.
    pub fn run_pruned_transformer_block(
        &self,
        weights: &TransformerBlockWeights,
        table: &DeviceTensor,
        hidden: &DeviceTensor,
        positions: &DeviceTensor,
        output: &DeviceTensor,
        timesteps: &[f32],
        modality_tags: &[i32],
        epsilon: f32,
        rope_theta: f32,
    ) -> Result<()> {
        let modulation = self.generate_pruned_adaln(weights, table, timesteps, modality_tags)?;
        self.run_transformer_block(
            weights, hidden,
            &modulation.shift_msa, &modulation.scale_msa, &modulation.gate_msa,
            &modulation.shift_mlp, &modulation.scale_mlp, &modulation.gate_mlp,
            positions, output, timesteps.len(), epsilon, rope_theta,
        )
    }

    /// Loads the checkpoint-wide AdaLN table automatically, then executes the pruned H3 stack.
    /// This is the preferred entry point for callers that do not need to reuse the table.
    pub fn run_pruned_transformer_stack_from_checkpoint<'a>(
        &self,
        checkpoint: &crate::safetensors::MappedSafetensorsSet,
        hidden_a: &'a DeviceTensor,
        hidden_b: &'a DeviceTensor,
        positions: &DeviceTensor,
        timesteps: &[f32],
        modality_tags: &[i32],
        layer_count: usize,
        ordinal: i32,
        hidden_size: usize,
        heads: usize,
        ffn_size: usize,
        qkv_layout: OriginalQkvLayout,
        epsilon: f32,
        rope_theta: f32,
    ) -> Result<&'a DeviceTensor> {
        let table = self.load_pruned_adaln_table(checkpoint, ordinal)?;
        self.run_pruned_transformer_stack(
            checkpoint, &table, hidden_a, hidden_b, positions, timesteps, modality_tags,
            layer_count, ordinal, hidden_size, heads, ffn_size, qkv_layout, epsilon, rope_theta,
        )
    }

    /// Executes the checkpoint-backed stack using dimensions and numerical constants
    /// read from the official transformer/config.json contract.
    pub fn run_pruned_transformer_stack_with_config<'a>(
        &self,
        checkpoint: &crate::safetensors::MappedSafetensorsSet,
        uploaded: &'a UploadedH3Sequence,
        config: &crate::model::H3TransformerConfig,
        ordinal: i32,
        qkv_layout: OriginalQkvLayout,
    ) -> Result<&'a DeviceTensor> {
        config.validate_supported()?;
        if uploaded.hidden_size != config.hidden_size ||
            uploaded.tokens == 0 ||
            uploaded.timesteps.len() != uploaded.tokens ||
            uploaded.modality_tags.len() != uploaded.tokens ||
            uploaded.scheduler_update_mask.len() != uploaded.tokens ||
            uploaded.hidden_a.shape != vec![uploaded.tokens as u64, config.hidden_size as u64] ||
            uploaded.hidden_b.shape != uploaded.hidden_a.shape ||
            uploaded.positions.shape != vec![uploaded.tokens as u64, 3] {
            return Err(anyhow!("uploaded H3 sequence dimensions do not match the selected transformer config"));
        }
        self.run_pruned_transformer_stack_from_checkpoint(
            checkpoint,
            &uploaded.hidden_a,
            &uploaded.hidden_b,
            &uploaded.positions,
            &uploaded.timesteps,
            &uploaded.modality_tags,
            config.num_layers,
            ordinal,
            config.hidden_size,
            config.num_attention_heads,
            config.ffn_dim,
            qkv_layout,
            config.norm_eps,
            config.rope_theta,
        )
    }

    /// Executes the full pruned H3 transformer stack while keeping only one layer's weights resident.
    /// Hidden states ping-pong between caller-owned GPU buffers; each layer's weights are
    /// released before the next layer is loaded, which is required for 12 GiB-class GPUs.
    pub fn run_pruned_transformer_stack<'a>(
        &self,
        checkpoint: &crate::safetensors::MappedSafetensorsSet,
        table: &DeviceTensor,
        hidden_a: &'a DeviceTensor,
        hidden_b: &'a DeviceTensor,
        positions: &DeviceTensor,
        timesteps: &[f32],
        modality_tags: &[i32],
        layer_count: usize,
        ordinal: i32,
        hidden_size: usize,
        heads: usize,
        ffn_size: usize,
        qkv_layout: OriginalQkvLayout,
        epsilon: f32,
        rope_theta: f32,
    ) -> Result<&'a DeviceTensor> {
        if !(1..=50).contains(&layer_count) {
            return Err(anyhow!("pruned H3 transformer stack must contain 1..50 layers"));
        }
        if timesteps.is_empty() || timesteps.len() != modality_tags.len() || timesteps.len() > 32768 {
            return Err(anyhow!("pruned H3 stack requires matching timestep/tag arrays with 1..32768 tokens"));
        }
        if hidden_size == 0 || hidden_size > 8192 || heads == 0 || heads > 56 || ffn_size == 0 || ffn_size > 14336 {
            return Err(anyhow!("invalid H3 transformer dimensions: hidden={hidden_size}, heads={heads}, ffn={ffn_size}"));
        }
        if !epsilon.is_finite() || epsilon <= 0.0 || !rope_theta.is_finite() || rope_theta <= 0.0 {
            return Err(anyhow!("invalid H3 normalization epsilon or RoPE theta"));
        }
        if timesteps.iter().any(|value| !value.is_finite() || !(0.0..=1.0).contains(value)) {
            return Err(anyhow!("pruned H3 stack timesteps must be finite values in [0,1]"));
        }
        if modality_tags.iter().any(|tag| !(0..=2).contains(tag)) {
            return Err(anyhow!("H3 modality tags must be video=0, text=1, or audio=2"));
        }
        let expected_positions_shape = vec![timesteps.len() as u64, 3];
        let expected_position_bytes = timesteps.len().checked_mul(3).and_then(|n| n.checked_mul(4))
            .ok_or_else(|| anyhow!("H3 position tensor byte count overflow"))?;
        if positions.element_type != DeviceElementType::F32 || positions.handle.is_null() ||
            positions.ordinal != ordinal || positions.shape != expected_positions_shape ||
            positions.bytes < expected_position_bytes {
            return Err(anyhow!("H3 positions must be an FP32 [tokens, 3] buffer on GPU {ordinal}"));
        }
        if table.element_type != DeviceElementType::F32 || table.handle.is_null() ||
            table.shape.len() != 2 || !(2..=4097).contains(&table.shape[0]) ||
            !(1..=64).contains(&table.shape[1]) ||
            table.bytes < (table.shape[0] as usize).saturating_mul(table.shape[1] as usize).saturating_mul(4) {
            return Err(anyhow!("pruned H3 AdaLN table must be FP32 [grid=2..4097, rank=1..64]"));
        }
        let expected_hidden_shape = vec![timesteps.len() as u64, hidden_size as u64];
        for (label, tensor) in [("hidden_a", hidden_a), ("hidden_b", hidden_b)] {
            if tensor.element_type != DeviceElementType::Bf16 || tensor.handle.is_null() ||
                tensor.ordinal != ordinal || tensor.shape != expected_hidden_shape ||
                tensor.bytes < timesteps.len().saturating_mul(hidden_size).saturating_mul(2) {
                return Err(anyhow!("{label} must be a BF16 [tokens, hidden] buffer on GPU {ordinal}"));
            }
        }
        if hidden_a.handle == hidden_b.handle {
            return Err(anyhow!("H3 transformer stack requires two distinct ping-pong hidden buffers"));
        }
        if table.ordinal != ordinal {
            return Err(anyhow!("pruned AdaLN table and transformer stack must use the same GPU"));
        }

        // Validate every layer's tensor inventory and AdaLN rank before the first
        // GPU weight upload or activation write. A malformed late layer must not
        // leave a partially executed stack in the caller's hidden buffers.
        for layer_index in 0..layer_count {
            let rank = validate_pruned_transformer_block_checkpoint(
                checkpoint, layer_index, hidden_size, heads, ffn_size,
            )?;
            if table.shape[1] != rank as u64 {
                return Err(anyhow!("layer {layer_index} AdaLN rank {rank} does not match checkpoint table rank {}", table.shape[1]));
            }
        }

        // These conditioning tensors are identical for every block. Upload once
        // rather than repeating two host-to-device transfers per transformer layer.
        let timestep_tensor = self.upload_f32_values(
            timesteps, vec![timesteps.len() as u64], ordinal, "H3 stack timesteps",
        )?;
        let modality_tensor = self.upload_i32_values(
            modality_tags, vec![modality_tags.len() as u64], ordinal, "H3 stack modality tags",
        )?;

        let mut current = hidden_a;
        for layer_index in 0..layer_count {
            let next = if current.handle == hidden_a.handle { hidden_b } else { hidden_a };
            // The weight set and generated modulation are intentionally scoped to this
            // iteration. They are dropped before the next layer is uploaded.
            let weights = self.load_pruned_transformer_block_weights(
                checkpoint, layer_index, ordinal, hidden_size, heads, ffn_size, qkv_layout,
            )?;
            let modulation = self.generate_pruned_adaln_from_device(
                &weights, table, &timestep_tensor, &modality_tensor, timesteps.len(),
            )?;
            self.run_transformer_block(
                &weights, current,
                &modulation.shift_msa, &modulation.scale_msa, &modulation.gate_msa,
                &modulation.shift_mlp, &modulation.scale_mlp, &modulation.gate_mlp,
                positions, next, timesteps.len(), epsilon, rope_theta,
            )?;
            current = next;
        }
        Ok(current)
    }

    /// Executes one transformer block using a resident static weight set and per-token conditioning.
    pub fn run_transformer_block(
        &self,
        weights: &TransformerBlockWeights,
        hidden: &DeviceTensor,
        shift_msa: &DeviceTensor,
        scale_msa: &DeviceTensor,
        gate_msa: &DeviceTensor,
        shift_mlp: &DeviceTensor,
        scale_mlp: &DeviceTensor,
        gate_mlp: &DeviceTensor,
        positions: &DeviceTensor,
        output: &DeviceTensor,
        tokens: usize,
        epsilon: f32,
        rope_theta: f32,
    ) -> Result<()> {
        if tokens == 0 || tokens > 32768 {
            return Err(anyhow!("native H3 reference block supports 1..32768 tokens"));
        }
        if !epsilon.is_finite() || epsilon <= 0.0 || !rope_theta.is_finite() || rope_theta <= 0.0 {
            return Err(anyhow!("invalid H3 normalization epsilon or RoPE theta"));
        }
        let hidden_elements = tokens.checked_mul(weights.hidden_size)
            .ok_or_else(|| anyhow!("H3 hidden-state element count overflow"))?;
        let hidden_bytes = hidden_elements.checked_mul(2)
            .ok_or_else(|| anyhow!("H3 hidden-state byte count overflow"))?;
        let modulation_bytes = hidden_elements.checked_mul(4)
            .ok_or_else(|| anyhow!("H3 FP32 modulation byte count overflow"))?;
        let position_bytes = tokens.checked_mul(3).and_then(|n| n.checked_mul(4))
            .ok_or_else(|| anyhow!("H3 position byte count overflow"))?;
        let dynamic = [
            ("hidden", hidden, hidden_bytes, DeviceElementType::Bf16),
            ("shift_msa", shift_msa, modulation_bytes, DeviceElementType::F32),
            ("scale_msa", scale_msa, modulation_bytes, DeviceElementType::F32),
            ("gate_msa", gate_msa, hidden_bytes, DeviceElementType::Bf16),
            ("shift_mlp", shift_mlp, modulation_bytes, DeviceElementType::F32),
            ("scale_mlp", scale_mlp, modulation_bytes, DeviceElementType::F32),
            ("gate_mlp", gate_mlp, hidden_bytes, DeviceElementType::Bf16),
            ("positions", positions, position_bytes, DeviceElementType::F32),
            ("output", output, hidden_bytes, DeviceElementType::Bf16),
        ];
        for (label, tensor, required_bytes, expected_type) in dynamic {
            if tensor.ordinal != weights.ordinal || tensor.bytes < required_bytes ||
                tensor.element_type != expected_type || tensor.handle.is_null() {
                return Err(anyhow!("H3 {label} tensor has an invalid device, dtype, or capacity"));
            }
        }
        let hidden_shape = vec![tokens as u64, weights.hidden_size as u64];
        let modulation_shape = hidden_shape.clone();
        for (label, tensor) in [
            ("shift_msa", shift_msa),
            ("scale_msa", scale_msa),
            ("gate_msa", gate_msa),
            ("shift_mlp", shift_mlp),
            ("scale_mlp", scale_mlp),
            ("gate_mlp", gate_mlp),
        ] {
            if tensor.shape != modulation_shape {
                return Err(anyhow!("H3 {label} tensor must have shape [tokens, hidden]"));
            }
        }
        if hidden.shape != hidden_shape || output.shape != hidden_shape || positions.shape != vec![tokens as u64, 3] {
            return Err(anyhow!("H3 hidden/output tensors must be [tokens, hidden] and positions [tokens, 3]"));
        }

        // The CUDA block uses separate scratch/output storage and does not promise
        // in-place operation. Reject aliases here rather than allowing a valid-looking
        // DeviceTensor set to corrupt a later kernel's inputs.
        let dynamic_handles = [
            hidden.handle, shift_msa.handle, scale_msa.handle, gate_msa.handle,
            shift_mlp.handle, scale_mlp.handle, gate_mlp.handle, positions.handle,
            output.handle,
        ];
        for index in 0..dynamic_handles.len() {
            if dynamic_handles[index].is_null() {
                return Err(anyhow!("H3 block received a null dynamic device buffer"));
            }
            if dynamic_handles[..index].contains(&dynamic_handles[index]) {
                return Err(anyhow!("H3 block dynamic tensors must use distinct device buffers"));
            }
        }

        let attention_width = weights.heads.checked_mul(128)
            .ok_or_else(|| anyhow!("H3 attention width overflow"))?;
        let static_specs = [
            ("norm1_weight", &weights.norm1_weight, vec![weights.hidden_size as u64]),
            ("q_weight", &weights.q_weight, vec![attention_width as u64, weights.hidden_size as u64]),
            ("k_weight", &weights.k_weight, vec![attention_width as u64, weights.hidden_size as u64]),
            ("v_weight", &weights.v_weight, vec![attention_width as u64, weights.hidden_size as u64]),
            ("q_norm_weight", &weights.q_norm_weight, vec![128]),
            ("k_norm_weight", &weights.k_norm_weight, vec![128]),
            ("out_weight", &weights.out_weight, vec![weights.hidden_size as u64, attention_width as u64]),
            ("norm2_weight", &weights.norm2_weight, vec![weights.hidden_size as u64]),
            ("ffn_in_weight", &weights.ffn_in_weight, vec![(2 * weights.ffn_size) as u64, weights.hidden_size as u64]),
            ("ffn_out_weight", &weights.ffn_out_weight, vec![weights.hidden_size as u64, weights.ffn_size as u64]),
        ];
        for (index, (label, tensor, expected_shape)) in static_specs.into_iter().enumerate() {
            let bit = match index { 1 => 1u32, 2 => 2, 3 => 4, 6 => 8, 8 => 16, 9 => 32, _ => 0 };
            let quantized = bit != 0 && weights.convrot_mask & bit != 0;
            let element_bytes = if quantized { 1usize } else { 2usize };
            let expected_bytes = expected_shape.iter().try_fold(element_bytes, |bytes, dimension| {
                bytes.checked_mul(usize::try_from(*dimension).ok()?)
            }).ok_or_else(|| anyhow!("H3 {label} expected byte count overflow"))?;
            let expected_type = if quantized { DeviceElementType::I8 } else { DeviceElementType::Bf16 };
            if tensor.element_type != expected_type || tensor.ordinal != weights.ordinal ||
                tensor.shape != expected_shape || tensor.bytes < expected_bytes || tensor.handle.is_null() {
                return Err(anyhow!("H3 {label} weight has an invalid device, dtype, shape, or capacity"));
            }
        }
        for (label, scale, bit) in [
            ("q", &weights.q_weight_scale, 1u32), ("k", &weights.k_weight_scale, 2u32),
            ("v", &weights.v_weight_scale, 4u32), ("attention output", &weights.out_weight_scale, 8u32),
            ("FFN input", &weights.ffn_in_weight_scale, 16u32), ("FFN output", &weights.ffn_out_weight_scale, 32u32),
        ] {
            if weights.convrot_mask & bit != 0 {
                let tensor = scale.as_ref().ok_or_else(|| anyhow!("H3 ConvRot {label} projection is missing FP32 scales"))?;
                if tensor.element_type != DeviceElementType::F32 || tensor.ordinal != weights.ordinal || tensor.handle.is_null() {
                    return Err(anyhow!("H3 ConvRot {label} scale has invalid device or dtype"));
                }
            } else if scale.is_some() { return Err(anyhow!("H3 unquantized {label} projection unexpectedly has a scale")); }
        }
        if weights.hidden_size == 0 || weights.heads == 0 || weights.ffn_size == 0 {
            return Err(anyhow!("H3 transformer block weights contain zero dimensions"));
        }

        let tokens_i32 = i32::try_from(tokens).map_err(|_| anyhow!("token count exceeds native ABI range"))?;
        let hidden_i32 = i32::try_from(weights.hidden_size).map_err(|_| anyhow!("hidden size exceeds native ABI range"))?;
        let heads_i32 = i32::try_from(weights.heads).map_err(|_| anyhow!("head count exceeds native ABI range"))?;
        let ffn_i32 = i32::try_from(weights.ffn_size).map_err(|_| anyhow!("FFN size exceeds native ABI range"))?;
        let args = TransformerBlockArgs {
            hidden: hidden.handle,
            norm1_weight: weights.norm1_weight.handle,
            shift_msa: shift_msa.handle,
            scale_msa: scale_msa.handle,
            gate_msa: gate_msa.handle,
            q_weight: weights.q_weight.handle,
            k_weight: weights.k_weight.handle,
            v_weight: weights.v_weight.handle,
            q_weight_scale: weights.q_weight_scale.as_ref().map_or(std::ptr::null_mut(), |x| x.handle),
            k_weight_scale: weights.k_weight_scale.as_ref().map_or(std::ptr::null_mut(), |x| x.handle),
            v_weight_scale: weights.v_weight_scale.as_ref().map_or(std::ptr::null_mut(), |x| x.handle),
            out_weight_scale: weights.out_weight_scale.as_ref().map_or(std::ptr::null_mut(), |x| x.handle),
            ffn_in_weight_scale: weights.ffn_in_weight_scale.as_ref().map_or(std::ptr::null_mut(), |x| x.handle),
            ffn_out_weight_scale: weights.ffn_out_weight_scale.as_ref().map_or(std::ptr::null_mut(), |x| x.handle),
            convrot_mask: weights.convrot_mask,
            q_norm_weight: weights.q_norm_weight.handle,
            k_norm_weight: weights.k_norm_weight.handle,
            positions: positions.handle,
            out_weight: weights.out_weight.handle,
            norm2_weight: weights.norm2_weight.handle,
            shift_mlp: shift_mlp.handle,
            scale_mlp: scale_mlp.handle,
            gate_mlp: gate_mlp.handle,
            ffn_in_weight: weights.ffn_in_weight.handle,
            ffn_out_weight: weights.ffn_out_weight.handle,
            output: output.handle,
            tokens: tokens_i32,
            hidden_size: hidden_i32,
            heads: heads_i32,
            ffn_size: ffn_i32,
            epsilon,
            rope_theta,
        };
        let status = unsafe { (self.transformer_block_bf16)(&args) };
        if status != 0 {
            return Err(anyhow!("native H3 transformer block failed ({status}): {}", unsafe { read_error(self.last_error) }));
        }
        Ok(())
    }

    /// Validates and uploads one complete BF16 transformer block's static weights.
    /// All shapes are checked before any GPU allocation, and the aggregate VRAM budget
    /// is checked before the first upload so a partial block is not left resident.
    pub fn load_transformer_block_weights(
        &self,
        checkpoint: &crate::safetensors::MappedSafetensorsSet,
        names: &TransformerBlockTensorNames,
        ordinal: i32,
        hidden_size: usize,
        heads: usize,
        ffn_size: usize,
    ) -> Result<TransformerBlockWeights> {
        if hidden_size == 0 || hidden_size > 8192 || heads == 0 || heads > 56 || ffn_size == 0 || ffn_size > 14336 {
            return Err(anyhow!("invalid H3 transformer dimensions: hidden={hidden_size}, heads={heads}, ffn={ffn_size}"));
        }
        let inner = heads.checked_mul(128).ok_or_else(|| anyhow!("attention width overflow"))?;
        let specs: [(&str, &str, Vec<u64>); 10] = [
            ("norm1_weight", &names.norm1_weight, vec![hidden_size as u64]),
            ("q_weight", &names.q_weight, vec![inner as u64, hidden_size as u64]),
            ("k_weight", &names.k_weight, vec![inner as u64, hidden_size as u64]),
            ("v_weight", &names.v_weight, vec![inner as u64, hidden_size as u64]),
            ("q_norm_weight", &names.q_norm_weight, vec![128]),
            ("k_norm_weight", &names.k_norm_weight, vec![128]),
            ("out_weight", &names.out_weight, vec![hidden_size as u64, inner as u64]),
            ("norm2_weight", &names.norm2_weight, vec![hidden_size as u64]),
            ("ffn_in_weight", &names.ffn_in_weight, vec![(2 * ffn_size) as u64, hidden_size as u64]),
            ("ffn_out_weight", &names.ffn_out_weight, vec![hidden_size as u64, ffn_size as u64]),
        ];
        let mut total_bytes = 0usize;
        for (role, name, expected_shape) in &specs {
            let info = checkpoint.tensor_info(name)
                .ok_or_else(|| anyhow!("checkpoint is missing {role} tensor '{name}'"))?;
            if info.dtype != "BF16" {
                return Err(anyhow!("{role} tensor '{name}' must be BF16, found {}", info.dtype));
            }
            if info.shape.as_slice() != expected_shape.as_slice() {
                return Err(anyhow!("{role} tensor '{name}' has shape {:?}; expected {:?}", info.shape, expected_shape));
            }
            let bytes = usize::try_from(info.end - info.start)
                .map_err(|_| anyhow!("{role} tensor '{name}' exceeds addressable memory"))?;
            total_bytes = total_bytes.checked_add(bytes)
                .ok_or_else(|| anyhow!("transformer block weight byte count overflow"))?;
        }
        let adaln_output = 18usize.checked_mul(hidden_size).ok_or_else(|| anyhow!("AdaLN output dimension overflow"))?;
        let adaln_weight_info = checkpoint.tensor_info(&names.adaln_proj_weight)
            .ok_or_else(|| anyhow!("checkpoint is missing pruned AdaLN weight '{}'", names.adaln_proj_weight))?;
        let adaln_rank = adaln_weight_info.shape.get(1).copied().unwrap_or(0) as usize;
        if adaln_weight_info.dtype != "F32" || adaln_weight_info.shape.len() != 2 ||
            adaln_weight_info.shape[0] != adaln_output as u64 || !(1..=64).contains(&adaln_rank) {
            return Err(anyhow!("pruned AdaLN weight '{}' must be F32 [3*6*hidden, rank<=64], got {} {:?}", names.adaln_proj_weight, adaln_weight_info.dtype, adaln_weight_info.shape));
        }
        let adaln_bias_info = checkpoint.tensor_info(&names.adaln_proj_bias)
            .ok_or_else(|| anyhow!("checkpoint is missing pruned AdaLN bias '{}'", names.adaln_proj_bias))?;
        if adaln_bias_info.dtype != "F32" || adaln_bias_info.shape.as_slice() != [adaln_output as u64] {
            return Err(anyhow!("pruned AdaLN bias '{}' must be F32 [{}], got {} {:?}", names.adaln_proj_bias, adaln_output, adaln_bias_info.dtype, adaln_bias_info.shape));
        }
        for (label, info) in [("AdaLN projection", adaln_weight_info), ("AdaLN bias", adaln_bias_info)] {
            total_bytes = total_bytes.checked_add(usize::try_from(info.end - info.start)
                .map_err(|_| anyhow!("{label} exceeds addressable memory"))?)
                .ok_or_else(|| anyhow!("transformer block weight byte count overflow"))?;
        }
        let (free_bytes, total_vram) = self.memory_info(ordinal)?;
        const RESERVED_BYTES: usize = 512 * 1024 * 1024;
        let available = free_bytes.saturating_sub(RESERVED_BYTES);
        if total_bytes > available {
            return Err(anyhow!(
                "one H3 block needs {:.2} GiB of BF16 weights, but GPU {ordinal} has {:.2} GiB available after a 512 MiB runtime reserve (free {:.2} GiB / total {:.2} GiB)",
                total_bytes as f64 / 1_073_741_824.0,
                available as f64 / 1_073_741_824.0,
                free_bytes as f64 / 1_073_741_824.0,
                total_vram as f64 / 1_073_741_824.0
            ));
        }

        let norm1_weight = self.upload_bf16_tensor(checkpoint, &names.norm1_weight, ordinal)?;
        let q_weight = self.upload_bf16_tensor(checkpoint, &names.q_weight, ordinal)?;
        let k_weight = self.upload_bf16_tensor(checkpoint, &names.k_weight, ordinal)?;
        let v_weight = self.upload_bf16_tensor(checkpoint, &names.v_weight, ordinal)?;
        let q_norm_weight = self.upload_bf16_tensor(checkpoint, &names.q_norm_weight, ordinal)?;
        let k_norm_weight = self.upload_bf16_tensor(checkpoint, &names.k_norm_weight, ordinal)?;
        let out_weight = self.upload_bf16_tensor(checkpoint, &names.out_weight, ordinal)?;
        let norm2_weight = self.upload_bf16_tensor(checkpoint, &names.norm2_weight, ordinal)?;
        let ffn_in_weight = self.upload_bf16_tensor(checkpoint, &names.ffn_in_weight, ordinal)?;
        let ffn_out_weight = self.upload_bf16_tensor(checkpoint, &names.ffn_out_weight, ordinal)?;
        let adaln_proj_weight = self.upload_f32_tensor(checkpoint, &names.adaln_proj_weight, ordinal)?;
        let adaln_proj_bias = self.upload_f32_tensor(checkpoint, &names.adaln_proj_bias, ordinal)?;

        Ok(TransformerBlockWeights {
            norm1_weight, q_weight, k_weight, v_weight,
            q_weight_scale: None, k_weight_scale: None, v_weight_scale: None,
            out_weight_scale: None, ffn_in_weight_scale: None, ffn_out_weight_scale: None, convrot_mask: 0,
            q_norm_weight, k_norm_weight, out_weight, norm2_weight, ffn_in_weight, ffn_out_weight,
            adaln_proj_weight, adaln_proj_bias, adaln_rank,
            hidden_size, heads, ffn_size, total_bytes, ordinal,
        })
    }

    pub fn report(&self) -> &str {
        &self.device_report
    }

    pub fn tensor_test(&self) -> Result<String> {
        if self.device_count == 0 { return Err(anyhow!("no CUDA-capable GPU was found")); }
        let a_host = [1.0f32, 2.0, 3.0, 4.0];
        let b_host = [5.0f32, 6.0, 7.0, 8.0, 9.0, 10.0];
        let expected = [21.0f32, 24.0, 27.0, 47.0, 54.0, 61.0];
        let mut actual = [0.0f32; 6];
        let bytes_a = std::mem::size_of_val(&a_host);
        let bytes_b = std::mem::size_of_val(&b_host);
        let bytes_c = std::mem::size_of_val(&actual);
        unsafe {
            let a = (self.buffer_create)(0, bytes_a);
            if a.is_null() { return Err(anyhow!("CUDA tensor A allocation failed: {}", read_error(self.last_error))); }
            let b = (self.buffer_create)(0, bytes_b);
            if b.is_null() { let error = read_error(self.last_error); (self.buffer_destroy)(a); return Err(anyhow!("CUDA tensor B allocation failed: {error}")); }
            let c = (self.buffer_create)(0, bytes_c);
            if c.is_null() { let error = read_error(self.last_error); (self.buffer_destroy)(b); (self.buffer_destroy)(a); return Err(anyhow!("CUDA tensor C allocation failed: {error}")); }
            let result = (|| -> Result<()> {
                let status = (self.buffer_upload)(a, a_host.as_ptr().cast(), bytes_a);
                if status != 0 { return Err(anyhow!("tensor A upload failed ({status}): {}", read_error(self.last_error))); }
                let status = (self.buffer_upload)(b, b_host.as_ptr().cast(), bytes_b);
                if status != 0 { return Err(anyhow!("tensor B upload failed ({status}): {}", read_error(self.last_error))); }
                let status = (self.sgemm_f32)(a, b, c, 2, 3, 2);
                if status != 0 { return Err(anyhow!("native row-major SGEMM failed ({status}): {}", read_error(self.last_error))); }
                let status = (self.buffer_download)(c, actual.as_mut_ptr().cast(), bytes_c);
                if status != 0 { return Err(anyhow!("tensor C download failed ({status}): {}", read_error(self.last_error))); }
                Ok(())
            })();
            (self.buffer_destroy)(c); (self.buffer_destroy)(b); (self.buffer_destroy)(a);
            result?;
        }
        let max_error = actual.iter().zip(expected.iter()).map(|(got, want)| (got - want).abs()).fold(0.0f32, f32::max);
        if max_error > 1e-4 { return Err(anyhow!("row-major CUDA GEMM mismatch: expected {expected:?}, received {actual:?}")); }
        Ok(format!("PASS — row-major 2×2 × 2×3 FP32 GEMM; result {actual:?}; max error {max_error:.6}"))
    }

    pub fn bf16_test(&self) -> Result<String> {
        if self.device_count == 0 { return Err(anyhow!("no CUDA-capable GPU was found")); }
        fn bf16(value: f32) -> u16 { let bits = value.to_bits(); ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16 }
        fn from_bf16(value: u16) -> f32 { f32::from_bits((value as u32) << 16) }
        let a_host = [bf16(1.0), bf16(2.0), bf16(3.0), bf16(4.0)];
        let b_host = [bf16(5.0), bf16(6.0), bf16(7.0), bf16(8.0), bf16(9.0), bf16(10.0)];
        let expected = [21.0f32, 24.0, 27.0, 47.0, 54.0, 61.0];
        let mut actual = [0u16; 6];
        let bytes_a = std::mem::size_of_val(&a_host);
        let bytes_b = std::mem::size_of_val(&b_host);
        let bytes_c = std::mem::size_of_val(&actual);
        unsafe {
            let a = (self.buffer_create)(0, bytes_a);
            if a.is_null() { return Err(anyhow!("BF16 tensor A allocation failed: {}", read_error(self.last_error))); }
            let b = (self.buffer_create)(0, bytes_b);
            if b.is_null() { let error = read_error(self.last_error); (self.buffer_destroy)(a); return Err(anyhow!("BF16 tensor B allocation failed: {error}")); }
            let c = (self.buffer_create)(0, bytes_c);
            if c.is_null() { let error = read_error(self.last_error); (self.buffer_destroy)(b); (self.buffer_destroy)(a); return Err(anyhow!("BF16 tensor C allocation failed: {error}")); }
            let result = (|| -> Result<()> {
                let status = (self.buffer_upload)(a, a_host.as_ptr().cast(), bytes_a);
                if status != 0 { return Err(anyhow!("BF16 tensor A upload failed ({status}): {}", read_error(self.last_error))); }
                let status = (self.buffer_upload)(b, b_host.as_ptr().cast(), bytes_b);
                if status != 0 { return Err(anyhow!("BF16 tensor B upload failed ({status}): {}", read_error(self.last_error))); }
                let status = (self.gemm_bf16)(a, b, c, 2, 3, 2);
                if status != 0 { return Err(anyhow!("cuBLAS row-major BF16 GEMM failed ({status}): {}", read_error(self.last_error))); }
                let status = (self.buffer_download)(c, actual.as_mut_ptr().cast(), bytes_c);
                if status != 0 { return Err(anyhow!("BF16 tensor C download failed ({status}): {}", read_error(self.last_error))); }
                Ok(())
            })();
            (self.buffer_destroy)(c); (self.buffer_destroy)(b); (self.buffer_destroy)(a);
            result?;
        }
        let actual_f32 = actual.map(from_bf16);
        let max_error = actual_f32.iter().zip(expected.iter()).map(|(got, want)| (got - want).abs()).fold(0.0f32, f32::max);
        if max_error > 0.25 { return Err(anyhow!("row-major BF16 GEMM mismatch: expected {expected:?}, received {actual_f32:?}")); }
        Ok(format!("PASS — row-major 2×2 × 2×3 BF16 Tensor Core GEMM; result {actual_f32:?}; max error {max_error:.6}"))
    }

    pub fn linear_bf16_test(&self) -> Result<String> {
        if self.device_count == 0 { return Err(anyhow!("no CUDA-capable GPU was found")); }
        fn bf16(value: f32) -> u16 { let bits = value.to_bits(); ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16 }
        fn from_bf16(value: u16) -> f32 { f32::from_bits((value as u32) << 16) }
        let input_host = [bf16(1.0), bf16(2.0), bf16(3.0), bf16(4.0)];
        let weight_host = [bf16(5.0), bf16(6.0), bf16(7.0), bf16(8.0), bf16(9.0), bf16(10.0)];
        let expected = [17.0f32, 23.0, 29.0, 39.0, 53.0, 67.0];
        let mut output_host = [0u16; 6];
        let input_bytes = std::mem::size_of_val(&input_host);
        let weight_bytes = std::mem::size_of_val(&weight_host);
        let output_bytes = std::mem::size_of_val(&output_host);
        unsafe {
            let input = (self.buffer_create)(0, input_bytes);
            if input.is_null() { return Err(anyhow!("Linear input allocation failed: {}", read_error(self.last_error))); }
            let weight = (self.buffer_create)(0, weight_bytes);
            if weight.is_null() { let e=read_error(self.last_error); (self.buffer_destroy)(input); return Err(anyhow!("Linear weight allocation failed: {e}")); }
            let output = (self.buffer_create)(0, output_bytes);
            if output.is_null() { let e=read_error(self.last_error); (self.buffer_destroy)(weight); (self.buffer_destroy)(input); return Err(anyhow!("Linear output allocation failed: {e}")); }
            let result = (|| -> Result<()> {
                for (label, buffer, source, bytes) in [
                    ("input", input, input_host.as_ptr().cast::<c_void>(), input_bytes),
                    ("weight", weight, weight_host.as_ptr().cast::<c_void>(), weight_bytes),
                ] {
                    let status = (self.buffer_upload)(buffer, source, bytes);
                    if status != 0 { return Err(anyhow!("Linear {label} upload failed ({status}): {}", read_error(self.last_error))); }
                }
                let status = (self.linear_bf16)(input, weight, output, 2, 2, 3);
                if status != 0 { return Err(anyhow!("BF16 PyTorch Linear failed ({status}): {}", read_error(self.last_error))); }
                let status = (self.buffer_download)(output, output_host.as_mut_ptr().cast(), output_bytes);
                if status != 0 { return Err(anyhow!("Linear output download failed ({status}): {}", read_error(self.last_error))); }
                Ok(())
            })();
            (self.buffer_destroy)(output); (self.buffer_destroy)(weight); (self.buffer_destroy)(input);
            result?;
        }
        let actual = output_host.map(from_bf16);
        let max_error = actual.iter().zip(expected.iter()).map(|(got, want)| (got - want).abs()).fold(0.0f32, f32::max);
        if max_error > 0.25 { return Err(anyhow!("BF16 Linear mismatch: expected {expected:?}, received {actual:?}")); }
        Ok(format!("PASS — PyTorch-layout BF16 Linear [2,2] × weight [3,2] → [2,3]; max error {max_error:.6}"))
    }

    pub fn rmsnorm_test(&self) -> Result<String> {
        if self.device_count == 0 { return Err(anyhow!("no CUDA-capable GPU was found")); }
        fn bf16(value: f32) -> u16 {
            let bits = value.to_bits();
            ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16
        }
        fn from_bf16(value: u16) -> f32 { f32::from_bits((value as u32) << 16) }
        let input_host = [bf16(1.0), bf16(2.0), bf16(3.0), bf16(4.0)];
        let weight_host = [bf16(1.0), bf16(1.0), bf16(1.0), bf16(1.0)];
        let mut output_host = [0u16; 4];
        let matrix_bytes = std::mem::size_of_val(&input_host);
        let weight_bytes = std::mem::size_of_val(&weight_host);
        unsafe {
            let input = (self.buffer_create)(0, matrix_bytes);
            if input.is_null() { return Err(anyhow!("RMSNorm input allocation failed: {}", read_error(self.last_error))); }
            let weight = (self.buffer_create)(0, weight_bytes);
            if weight.is_null() { let error = read_error(self.last_error); (self.buffer_destroy)(input); return Err(anyhow!("RMSNorm weight allocation failed: {error}")); }
            let output = (self.buffer_create)(0, matrix_bytes);
            if output.is_null() { let error = read_error(self.last_error); (self.buffer_destroy)(weight); (self.buffer_destroy)(input); return Err(anyhow!("RMSNorm output allocation failed: {error}")); }
            let result = (|| -> Result<()> {
                for (label, buffer, source, bytes) in [("input", input, input_host.as_ptr().cast::<c_void>(), matrix_bytes), ("weight", weight, weight_host.as_ptr().cast::<c_void>(), weight_bytes)] {
                    let status = (self.buffer_upload)(buffer, source, bytes);
                    if status != 0 { return Err(anyhow!("RMSNorm {label} upload failed ({status}): {}", read_error(self.last_error))); }
                }
                let status = (self.rmsnorm_bf16)(input, weight, output, 1, 4, 1e-6);
                if status != 0 { return Err(anyhow!("BF16 RMSNorm kernel failed ({status}): {}", read_error(self.last_error))); }
                let status = (self.buffer_download)(output, output_host.as_mut_ptr().cast(), matrix_bytes);
                if status != 0 { return Err(anyhow!("RMSNorm output download failed ({status}): {}", read_error(self.last_error))); }
                Ok(())
            })();
            (self.buffer_destroy)(output); (self.buffer_destroy)(weight); (self.buffer_destroy)(input);
            result?;
        }
        let actual = output_host.map(from_bf16);
        let rms = (7.5f32 + 1e-6).sqrt();
        let expected = [1.0 / rms, 2.0 / rms, 3.0 / rms, 4.0 / rms];
        let max_error = actual.iter().zip(expected.iter()).map(|(got, want)| (got - want).abs()).fold(0.0f32, f32::max);
        if max_error > 0.01 { return Err(anyhow!("BF16 RMSNorm mismatch: expected {expected:?}, received {actual:?}")); }
        Ok(format!("PASS — native BF16 RMSNorm on GPU; output {actual:?}; max error {max_error:.6}"))
    }

    pub fn swiglu_test(&self) -> Result<String> {
        if self.device_count == 0 { return Err(anyhow!("no CUDA-capable GPU was found")); }
        fn bf16(value: f32) -> u16 { let bits = value.to_bits(); ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16 }
        fn from_bf16(value: u16) -> f32 { f32::from_bits((value as u32) << 16) }
        let input_host = [bf16(1.0), bf16(2.0), bf16(3.0), bf16(4.0), bf16(0.0), bf16(1.0), bf16(2.0), bf16(-1.0)];
        let mut output_host = [0u16; 4];
        let input_bytes = std::mem::size_of_val(&input_host);
        let output_bytes = std::mem::size_of_val(&output_host);
        unsafe {
            let input = (self.buffer_create)(0, input_bytes);
            if input.is_null() { return Err(anyhow!("SwiGLU input allocation failed: {}", read_error(self.last_error))); }
            let output = (self.buffer_create)(0, output_bytes);
            if output.is_null() { let error = read_error(self.last_error); (self.buffer_destroy)(input); return Err(anyhow!("SwiGLU output allocation failed: {error}")); }
            let result = (|| -> Result<()> {
                let status = (self.buffer_upload)(input, input_host.as_ptr().cast(), input_bytes);
                if status != 0 { return Err(anyhow!("SwiGLU input upload failed ({status}): {}", read_error(self.last_error))); }
                let status = (self.swiglu_bf16)(input, output, 1, 4);
                if status != 0 { return Err(anyhow!("BF16 SwiGLU kernel failed ({status}): {}", read_error(self.last_error))); }
                let status = (self.buffer_download)(output, output_host.as_mut_ptr().cast(), output_bytes);
                if status != 0 { return Err(anyhow!("SwiGLU output download failed ({status}): {}", read_error(self.last_error))); }
                Ok(())
            })();
            (self.buffer_destroy)(output); (self.buffer_destroy)(input);
            result?;
        }
        let actual = output_host.map(from_bf16);
        let expected = [0.0, 2.0 * from_bf16(bf16(1.0 / (1.0 + (-1.0f32).exp()))), 3.0 * from_bf16(bf16(1.0 / (1.0 + (-2.0f32).exp()))), 4.0 * from_bf16(bf16(1.0 / (1.0 + 1.0f32.exp())))].map(|value| from_bf16(bf16(value)));
        let max_error = actual.iter().zip(expected.iter()).map(|(got, want)| (got - want).abs()).fold(0.0f32, f32::max);
        if max_error > 0.02 { return Err(anyhow!("BF16 SwiGLU mismatch: expected {expected:?}, received {actual:?}")); }
        Ok(format!("PASS — native BF16 SwiGLU on GPU; output {actual:?}; max error {max_error:.6}"))
    }

    pub fn rope_3axis_test(&self) -> Result<String> {
        if self.device_count == 0 { return Err(anyhow!("no CUDA-capable GPU was found")); }
        fn bf16(value: f32) -> u16 { let bits = value.to_bits(); ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16 }
        fn from_bf16(value: u16) -> f32 { f32::from_bits((value as u32) << 16) }
        let input_host: Vec<u16> = (1..=128).map(|v| bf16(v as f32)).collect();
        let positions_host = [1.25f32, -0.5, 3.0];
        let mut output_host = vec![0u16; 128];
        let tensor_bytes = input_host.len() * std::mem::size_of::<u16>();
        let position_bytes = std::mem::size_of_val(&positions_host);
        unsafe {
            let input = (self.buffer_create)(0, tensor_bytes);
            if input.is_null() { return Err(anyhow!("RoPE input allocation failed: {}", read_error(self.last_error))); }
            let positions = (self.buffer_create)(0, position_bytes);
            if positions.is_null() { let error = read_error(self.last_error); (self.buffer_destroy)(input); return Err(anyhow!("RoPE positions allocation failed: {error}")); }
            let output = (self.buffer_create)(0, tensor_bytes);
            if output.is_null() { let error = read_error(self.last_error); (self.buffer_destroy)(positions); (self.buffer_destroy)(input); return Err(anyhow!("RoPE output allocation failed: {error}")); }
            let result = (|| -> Result<()> {
                for (label, buffer, source, bytes) in [("input", input, input_host.as_ptr().cast::<c_void>(), tensor_bytes), ("positions", positions, positions_host.as_ptr().cast::<c_void>(), position_bytes)] {
                    let status = (self.buffer_upload)(buffer, source, bytes);
                    if status != 0 { return Err(anyhow!("RoPE {label} upload failed ({status}): {}", read_error(self.last_error))); }
                }
                let status = (self.rope_3axis_bf16)(input, positions, output, 1, 1, 10000.0);
                if status != 0 { return Err(anyhow!("H3 three-axis BF16 RoPE kernel failed ({status}): {}", read_error(self.last_error))); }
                let status = (self.buffer_download)(output, output_host.as_mut_ptr().cast(), tensor_bytes);
                if status != 0 { return Err(anyhow!("RoPE output download failed ({status}): {}", read_error(self.last_error))); }
                Ok(())
            })();
            (self.buffer_destroy)(output); (self.buffer_destroy)(positions); (self.buffer_destroy)(input);
            result?;
        }
        let mut expected = vec![0.0f32; 128];
        for channel in 0..128 {
            if channel >= 96 { expected[channel] = from_bf16(input_host[channel]); continue; }
            let pair = if channel < 48 { channel } else { channel - 48 };
            let axis = pair / 16;
            let frequency = pair % 16;
            let angle = positions_host[axis] * 10000.0f32.powf(-(frequency as f32) / 16.0);
            let cosine = from_bf16(bf16(angle.cos()));
            let sine = from_bf16(bf16(angle.sin()));
            let partner = if channel < 48 { channel + 48 } else { channel - 48 };
            let current = from_bf16(input_host[channel]);
            let other = from_bf16(input_host[partner]);
            let cosine_product = bf16(current * cosine);
            let sine_product = bf16((if channel < 48 { -other } else { other }) * sine);
            expected[channel] = from_bf16(bf16(from_bf16(cosine_product) + from_bf16(sine_product)));
        }
        let actual = output_host.iter().copied().map(from_bf16).collect::<Vec<_>>();
        let max_error = actual.iter().zip(expected.iter()).map(|(got, want)| (got - want).abs()).fold(0.0f32, f32::max);
        if max_error > 0.02 { return Err(anyhow!("H3 three-axis RoPE mismatch: max error {max_error:.6}")); }
        Ok(format!("PASS — H3 three-axis BF16 RoPE (t=1,h=2,w=3); max error {max_error:.6}"))
    }

    pub fn attention_reference_test(&self) -> Result<String> {
        if self.device_count == 0 { return Err(anyhow!("no CUDA-capable GPU was found")); }
        fn bf16(value: f32) -> u16 { let bits = value.to_bits(); ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16 }
        fn from_bf16(value: u16) -> f32 { f32::from_bits((value as u32) << 16) }
        const TOKENS: usize = 2;
        const HEAD_DIM: usize = 128;
        let query_host = vec![bf16(0.0); TOKENS * HEAD_DIM];
        let key_host = vec![bf16(0.0); TOKENS * HEAD_DIM];
        let mut value_host = vec![bf16(0.0); TOKENS * HEAD_DIM];
        for channel in 0..HEAD_DIM {
            value_host[channel] = bf16(2.0);
            value_host[HEAD_DIM + channel] = bf16(6.0);
        }
        let mask_host = [0.0f32, f32::NEG_INFINITY, f32::NEG_INFINITY, 0.0f32];
        let mut output_host = vec![0u16; TOKENS * HEAD_DIM];
        let mut unmasked_output_host = vec![0u16; TOKENS * HEAD_DIM];
        let tensor_bytes = query_host.len() * std::mem::size_of::<u16>();
        let mask_bytes = std::mem::size_of_val(&mask_host);
        unsafe {
            let query = (self.buffer_create)(0, tensor_bytes);
            if query.is_null() { return Err(anyhow!("attention query allocation failed: {}", read_error(self.last_error))); }
            let key = (self.buffer_create)(0, tensor_bytes);
            if key.is_null() { let e=read_error(self.last_error); (self.buffer_destroy)(query); return Err(anyhow!("attention key allocation failed: {e}")); }
            let value = (self.buffer_create)(0, tensor_bytes);
            if value.is_null() { let e=read_error(self.last_error); (self.buffer_destroy)(key); (self.buffer_destroy)(query); return Err(anyhow!("attention value allocation failed: {e}")); }
            let mask = (self.buffer_create)(0, mask_bytes);
            if mask.is_null() { let e=read_error(self.last_error); (self.buffer_destroy)(value); (self.buffer_destroy)(key); (self.buffer_destroy)(query); return Err(anyhow!("attention mask allocation failed: {e}")); }
            let output = (self.buffer_create)(0, tensor_bytes);
            if output.is_null() { let e=read_error(self.last_error); (self.buffer_destroy)(mask); (self.buffer_destroy)(value); (self.buffer_destroy)(key); (self.buffer_destroy)(query); return Err(anyhow!("attention output allocation failed: {e}")); }
            let result = (|| -> Result<()> {
                for (label, buffer, source, bytes) in [
                    ("query", query, query_host.as_ptr().cast::<c_void>(), tensor_bytes),
                    ("key", key, key_host.as_ptr().cast::<c_void>(), tensor_bytes),
                    ("value", value, value_host.as_ptr().cast::<c_void>(), tensor_bytes),
                    ("mask", mask, mask_host.as_ptr().cast::<c_void>(), mask_bytes),
                ] {
                    let status = (self.buffer_upload)(buffer, source, bytes);
                    if status != 0 { return Err(anyhow!("attention {label} upload failed ({status}): {}", read_error(self.last_error))); }
                }
                let status = (self.attention_reference_bf16)(query, key, value, std::ptr::null_mut(), output, TOKENS as i32, 1, 1.0 / (HEAD_DIM as f32).sqrt());
                if status != 0 { return Err(anyhow!("unmasked BF16 packed attention kernel failed ({status}): {}", read_error(self.last_error))); }
                let status = (self.buffer_download)(output, unmasked_output_host.as_mut_ptr().cast(), tensor_bytes);
                if status != 0 { return Err(anyhow!("unmasked attention output download failed ({status}): {}", read_error(self.last_error))); }
                let status = (self.attention_reference_bf16)(query, key, value, mask, output, TOKENS as i32, 1, 1.0 / (HEAD_DIM as f32).sqrt());
                if status != 0 { return Err(anyhow!("masked BF16 packed attention kernel failed ({status}): {}", read_error(self.last_error))); }
                let status = (self.buffer_download)(output, output_host.as_mut_ptr().cast(), tensor_bytes);
                if status != 0 { return Err(anyhow!("masked attention output download failed ({status}): {}", read_error(self.last_error))); }
                Ok(())
            })();
            (self.buffer_destroy)(output); (self.buffer_destroy)(mask); (self.buffer_destroy)(value); (self.buffer_destroy)(key); (self.buffer_destroy)(query);
            result?;
        }
        let actual = output_host.iter().copied().map(from_bf16).collect::<Vec<_>>();
        let unmasked_actual = unmasked_output_host.iter().copied().map(from_bf16).collect::<Vec<_>>();
        let mut max_error = 0.0f32;
        for token in 0..TOKENS {
            for channel in 0..HEAD_DIM {
                max_error = max_error.max((unmasked_actual[token * HEAD_DIM + channel] - 4.0).abs());
                let expected = if token == 0 { 2.0 } else { 6.0 };
                max_error = max_error.max((actual[token * HEAD_DIM + channel] - expected).abs());
            }
        }
        if max_error > 0.02 { return Err(anyhow!("BF16 attention mismatch (masked or unmasked): max error {max_error:.6}")); }
        Ok(format!("PASS — packed BF16 self-attention, stable softmax and additive mask; 2 tokens × 1 head × 128; max error {max_error:.6}"))
    }

    pub fn transformer_block_smoke_test(&self) -> Result<String> {
        if self.device_count == 0 { return Err(anyhow!("no CUDA-capable GPU was found")); }
        fn bf16(value: f32) -> u16 {
            let bits = value.to_bits();
            ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16
        }
        fn from_bf16(value: u16) -> f32 { f32::from_bits((value as u32) << 16) }
        const TOKENS: usize = 1;
        const HIDDEN: usize = 128;
        const HEADS: usize = 1;
        const FFN: usize = 64;

        // The attention branch is deliberately zeroed. The FFN branch is a sparse,
        // non-identity probe: hidden[0] feeds the value projection, hidden[1] feeds
        // the gate projection, and the first FFN output is added to hidden[0].
        let mut hidden_host = vec![bf16(0.0); TOKENS * HIDDEN];
        hidden_host[0] = bf16(1.0);
        hidden_host[1] = bf16(2.0);
        let norm_host = vec![bf16(1.0); HIDDEN];
        let zero_mod_f32 = vec![0.0f32; TOKENS * HIDDEN];
        let zero_gate = vec![bf16(0.0); TOKENS * HIDDEN];
        let mut gate_mlp_host = zero_gate.clone();
        gate_mlp_host[0] = bf16(0.5);
        let zero_qkv = vec![bf16(0.0); HIDDEN * HEADS * 128];
        let qk_norm = vec![bf16(1.0); 128];
        let positions = [0.0f32, 0.0, 0.0];
        let zero_out = vec![bf16(0.0); HIDDEN * HEADS * 128];
        let mut ffn_in_host = vec![bf16(0.0); 2 * FFN * HIDDEN];
        ffn_in_host[0] = bf16(1.0);
        ffn_in_host[FFN * HIDDEN + 1] = bf16(1.0);
        let mut ffn_out_host = vec![bf16(0.0); HIDDEN * FFN];
        ffn_out_host[0] = bf16(1.0);
        let mut output_host = vec![0u16; TOKENS * HIDDEN];

        let mut handles: Vec<*mut c_void> = Vec::new();
        let result = unsafe {
            (|| -> Result<String> {
                let mut upload = |source: *const c_void, bytes: usize, label: &str| -> Result<*mut c_void> {
                    let handle = (self.buffer_create)(0, bytes);
                    if handle.is_null() { return Err(anyhow!("H3 block {label} allocation failed: {}", read_error(self.last_error))); }
                    handles.push(handle);
                    let status = (self.buffer_upload)(handle, source, bytes);
                    if status != 0 { return Err(anyhow!("H3 block {label} upload failed ({status}): {}", read_error(self.last_error))); }
                    Ok(handle)
                };
                let hidden = upload(hidden_host.as_ptr().cast(), hidden_host.len() * 2, "hidden")?;
                let norm1 = upload(norm_host.as_ptr().cast(), norm_host.len() * 2, "norm1")?;
                let shift_msa = upload(zero_mod_f32.as_ptr().cast(), zero_mod_f32.len() * 4, "shift_msa")?;
                let scale_msa = upload(zero_mod_f32.as_ptr().cast(), zero_mod_f32.len() * 4, "scale_msa")?;
                let gate_msa = upload(zero_gate.as_ptr().cast(), zero_gate.len() * 2, "gate_msa")?;
                let q_weight = upload(zero_qkv.as_ptr().cast(), zero_qkv.len() * 2, "q_weight")?;
                let k_weight = upload(zero_qkv.as_ptr().cast(), zero_qkv.len() * 2, "k_weight")?;
                let v_weight = upload(zero_qkv.as_ptr().cast(), zero_qkv.len() * 2, "v_weight")?;
                let q_norm = upload(qk_norm.as_ptr().cast(), qk_norm.len() * 2, "q_norm")?;
                let k_norm = upload(qk_norm.as_ptr().cast(), qk_norm.len() * 2, "k_norm")?;
                let position_buffer = upload(positions.as_ptr().cast(), std::mem::size_of_val(&positions), "positions")?;
                let out_weight = upload(zero_out.as_ptr().cast(), zero_out.len() * 2, "out_weight")?;
                let norm2 = upload(norm_host.as_ptr().cast(), norm_host.len() * 2, "norm2")?;
                let shift_mlp = upload(zero_mod_f32.as_ptr().cast(), zero_mod_f32.len() * 4, "shift_mlp")?;
                let scale_mlp = upload(zero_mod_f32.as_ptr().cast(), zero_mod_f32.len() * 4, "scale_mlp")?;
                let gate_mlp = upload(gate_mlp_host.as_ptr().cast(), gate_mlp_host.len() * 2, "gate_mlp")?;
                let ffn_in = upload(ffn_in_host.as_ptr().cast(), ffn_in_host.len() * 2, "ffn_in")?;
                let ffn_out = upload(ffn_out_host.as_ptr().cast(), ffn_out_host.len() * 2, "ffn_out")?;
                drop(upload);

                let output = (self.buffer_create)(0, output_host.len() * 2);
                if output.is_null() { return Err(anyhow!("H3 block output allocation failed: {}", read_error(self.last_error))); }
                handles.push(output);
                let args = TransformerBlockArgs {
                    hidden, norm1_weight: norm1, shift_msa, scale_msa, gate_msa,
                    q_weight, k_weight, v_weight,
                    q_weight_scale: std::ptr::null_mut(), k_weight_scale: std::ptr::null_mut(), v_weight_scale: std::ptr::null_mut(),
                    out_weight_scale: std::ptr::null_mut(), ffn_in_weight_scale: std::ptr::null_mut(), ffn_out_weight_scale: std::ptr::null_mut(), convrot_mask: 0,
                    q_norm_weight: q_norm, k_norm_weight: k_norm,
                    positions: position_buffer, out_weight, norm2_weight: norm2,
                    shift_mlp, scale_mlp, gate_mlp, ffn_in_weight: ffn_in, ffn_out_weight: ffn_out,
                    output, tokens: TOKENS as i32, hidden_size: HIDDEN as i32, heads: HEADS as i32,
                    ffn_size: FFN as i32, epsilon: 1e-5, rope_theta: 10000.0,
                };
                let status = (self.transformer_block_bf16)(&args);
                if status != 0 { return Err(anyhow!("native H3 transformer block failed ({status}): {}", read_error(self.last_error))); }
                let status = (self.buffer_download)(output, output_host.as_mut_ptr().cast(), output_host.len() * 2);
                if status != 0 { return Err(anyhow!("H3 block output download failed ({status}): {}", read_error(self.last_error))); }
                Ok("native block executed".to_owned())
            })()
        };
        unsafe { for handle in handles.into_iter().rev() { (self.buffer_destroy)(handle); } }
        result?;

        // Independent CPU reference, with BF16 rounding at every native kernel boundary.
        let input = hidden_host.iter().copied().map(from_bf16).collect::<Vec<_>>();
        let mean_square = input.iter().map(|x| x * x).sum::<f32>() / HIDDEN as f32;
        let inverse_rms = (mean_square + 1e-5).sqrt().recip();
        let normalized_value = from_bf16(bf16(input[0] * inverse_rms));
        let normalized_gate = from_bf16(bf16(input[1] * inverse_rms));
        let silu = from_bf16(bf16(normalized_gate / (1.0 + (-normalized_gate).exp())));
        let ffn_activation = from_bf16(bf16(normalized_value * silu));
        let projected = from_bf16(bf16(ffn_activation));
        let gated_update = from_bf16(bf16(projected * from_bf16(gate_mlp_host[0])));
        let expected_first = from_bf16(bf16(input[0] + gated_update));
        let actual = output_host.iter().copied().map(from_bf16).collect::<Vec<_>>();
        let max_error = actual.iter().zip(input.iter()).enumerate()
            .map(|(index, (got, original))| {
                let expected = if index == 0 { expected_first } else { *original };
                (got - expected).abs()
            }).fold(0.0f32, f32::max);
        if max_error > 0.02 {
            return Err(anyhow!("H3 block nontrivial FFN reference mismatch: expected hidden[0]={expected_first}, received {}, max error {max_error:.6}", actual[0]));
        }
        if (actual[0] - input[0]).abs() < 0.01 {
            return Err(anyhow!("H3 block FFN parity probe unexpectedly followed the identity path"));
        }
        Ok(format!("PASS — native H3 block nontrivial FFN parity probe; hidden[0] {} → {}; max error {max_error:.6}", input[0], actual[0]))
    }

    pub fn self_test(&self) -> Result<String> {
        if self.device_count == 0 {
            return Err(anyhow!("no CUDA-capable GPU was found"));
        }
        let mut error = 0.0f32;
        let status = unsafe { (self.self_test)(0, &mut error) };
        if status != 0 {
            return Err(anyhow!("cuBLAS self-test failed ({status}): {}", unsafe { read_error(self.last_error) }));
        }
        Ok(format!("PASS — cuBLAS SGEMM executed on GPU 0. Maximum absolute error: {error:.6}"))
    }
}

unsafe fn read_error(last_error: LastError) -> String {
    let ptr = last_error();
    if ptr.is_null() {
        "no native diagnostic available".to_owned()
    } else {
        CStr::from_ptr(ptr).to_string_lossy().into_owned()
    }
}


#[cfg(test)]
mod checkpoint_layout_tests {
    use super::*;

    fn row_markers(rows: usize) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(rows * 2);
        for row in 0..rows {
            bytes.extend_from_slice(&(row as u16).to_le_bytes());
        }
        bytes
    }

    fn marker(bytes: &[u8], row: usize) -> u16 {
        u16::from_le_bytes([bytes[row * 2], bytes[row * 2 + 1]])
    }

    #[test]
    fn splits_per_head_interleaved_qkv_rows() {
        let source = row_markers(2 * 3 * 128);
        let q = split_original_qkv_projection(&source, 1, 2, 0, OriginalQkvLayout::InterleavedPerHead).unwrap();
        let k = split_original_qkv_projection(&source, 1, 2, 1, OriginalQkvLayout::InterleavedPerHead).unwrap();
        let v = split_original_qkv_projection(&source, 1, 2, 2, OriginalQkvLayout::InterleavedPerHead).unwrap();
        assert_eq!(marker(&q, 0), 0);
        assert_eq!(marker(&q, 128), 384);
        assert_eq!(marker(&k, 0), 128);
        assert_eq!(marker(&k, 128), 512);
        assert_eq!(marker(&v, 0), 256);
        assert_eq!(marker(&v, 128), 640);
    }

    #[test]
    fn splits_stacked_qkv_rows() {
        let source = row_markers(2 * 3 * 128);
        let q = split_original_qkv_projection(&source, 1, 2, 0, OriginalQkvLayout::Stacked).unwrap();
        let k = split_original_qkv_projection(&source, 1, 2, 1, OriginalQkvLayout::Stacked).unwrap();
        let v = split_original_qkv_projection(&source, 1, 2, 2, OriginalQkvLayout::Stacked).unwrap();
        assert_eq!(marker(&q, 0), 0);
        assert_eq!(marker(&q, 128), 128);
        assert_eq!(marker(&k, 0), 256);
        assert_eq!(marker(&k, 128), 384);
        assert_eq!(marker(&v, 0), 512);
        assert_eq!(marker(&v, 128), 640);
    }

    #[test]
    fn reorders_original_gate_value_rows_for_swiglu() {
        let source = row_markers(4);
        let converted = reorder_original_swiglu_projection(&source, 2, 1).unwrap();
        assert_eq!(marker(&converted, 0), 2);
        assert_eq!(marker(&converted, 1), 3);
        assert_eq!(marker(&converted, 2), 0);
        assert_eq!(marker(&converted, 3), 1);
    }

    #[test]
    fn rejects_invalid_fused_projection_payload_sizes() {
        assert!(split_original_qkv_projection(&[0; 4], 1, 1, 0, OriginalQkvLayout::InterleavedPerHead).is_err());
        assert!(reorder_original_swiglu_projection(&[0; 2], 2, 1).is_err());
    }
}
