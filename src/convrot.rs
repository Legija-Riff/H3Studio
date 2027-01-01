//! Native decoding of WanGP INT8 ConvRot checkpoint matrices.
use anyhow::{anyhow, Result};
use std::collections::BTreeMap;

pub fn is_wangp_int8_convrot(metadata: &BTreeMap<String, String>) -> bool {
    metadata.get("quantization_format").map(String::as_str) == Some("int8_convrot")
        && metadata.get("convrot_format").map(String::as_str) == Some("comfy_quant_v1")
}
pub fn group_size(columns: usize) -> Result<usize> {
    [256usize, 64, 16].into_iter().find(|g| columns % g == 0)
        .ok_or_else(|| anyhow!("INT8 ConvRot input width {columns} is not divisible by a supported group size"))
}
fn regular_hadamard(values: &mut [f32]) {
    let mut stride = 1usize;
    while stride < values.len() {
        let span = stride * 4;
        for base in (0..values.len()).step_by(span) {
            for offset in 0..stride {
                let a = values[base + offset];
                let b = values[base + stride + offset];
                let c = values[base + 2 * stride + offset];
                let d = values[base + 3 * stride + offset];
                values[base + offset] = a + b + c - d;
                values[base + stride + offset] = a + b - c + d;
                values[base + 2 * stride + offset] = a - b + c + d;
                values[base + 3 * stride + offset] = -a + b + c + d;
            }
        }
        stride *= 4;
    }
}

/// Dequantizes row-scaled INT8 ConvRot and reverses its normalized Hadamard
/// input-axis rotation. The output is row-major BF16, ready for native GEMM.
pub fn decode_to_bf16(weight:&[u8], scales:&[u8], rows:usize, columns:usize, group:usize)->Result<Vec<u8>> {
    if rows==0 || columns==0 || group==0 || columns%group!=0 || !group.is_power_of_two() {
        return Err(anyhow!("invalid INT8 ConvRot matrix dimensions"));
    }
    let elements=rows.checked_mul(columns).ok_or_else(||anyhow!("matrix size overflow"))?;
    if weight.len()!=elements { return Err(anyhow!("INT8 payload length mismatch")); }
    if scales.len()!=4 && scales.len()!=rows*4 { return Err(anyhow!("scale payload must contain one FP32 value or one per output row")); }
    let norm=(group as f32).sqrt().recip();
    let mut v=vec![0f32;group]; let mut out=Vec::with_capacity(elements*2);
    for row in 0..rows {
        let off=if scales.len()==4 {0} else {row*4};
        let scale=f32::from_le_bytes(scales[off..off+4].try_into().unwrap());
        if !scale.is_finite() || scale<=0.0 { return Err(anyhow!("invalid ConvRot scale at row {row}")); }
        for chunk in 0..columns/group {
            let start=row*columns+chunk*group;
            for j in 0..group { v[j]=(weight[start+j] as i8 as f32)*scale; }
            regular_hadamard(&mut v);
            for x in &v { out.extend_from_slice(&crate::dtype::f32_to_bf16(*x*norm).to_le_bytes()); }
        }
    }
    Ok(out)
}
#[cfg(test)]
mod tests {
 use super::*;
 #[test] fn reverses_wangp_regular_h4_rotation(){let w=[1i8,2,3,4].iter().map(|x|*x as u8).collect::<Vec<_>>();let b=decode_to_bf16(&w,&1f32.to_le_bytes(),1,4,4).unwrap();let v=b.chunks_exact(2).map(|x|crate::dtype::bf16_to_f32(u16::from_le_bytes([x[0],x[1]]))).collect::<Vec<_>>();let root=2.0f32;assert_eq!(v,vec![0.0/root,0.0/root,0.0/root,10.0/root]);}
 #[test] fn checks_row_scales(){let mut s=Vec::new();s.extend_from_slice(&1f32.to_le_bytes());s.extend_from_slice(&2f32.to_le_bytes());assert_eq!(decode_to_bf16(&[1;8],&s,2,4,4).unwrap().len(),16);assert!(decode_to_bf16(&[1;8],&[0;8],2,4,4).is_err());}
}
