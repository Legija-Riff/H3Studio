use anyhow::{bail, Context, Result};
use serde_json::Value;
use std::{collections::BTreeMap, fs::File, io::Read, path::Path};

#[derive(Debug)]
pub struct Inspection {
    pub tensor_count: usize,
    pub summary: String,
}

fn dtype_bytes(dtype: &str) -> Option<u64> {
    match dtype {
        "BOOL" | "U8" | "I8" | "F8_E4M3" | "F8_E5M2" | "F8_E4M3FN" => Some(1),
        "F16" | "BF16" | "I16" | "U16" => Some(2),
        "F32" | "I32" | "U32" => Some(4),
        "F64" | "I64" | "U64" => Some(8),
        _ => None,
    }
}

/// Validates the safetensors header, shapes, dtypes, and every payload range.
/// Tensor payload bytes are never deserialized, executed, or copied into memory.
pub fn inspect(path: &Path) -> Result<Inspection> {
    let mut file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let file_len = file.metadata()?.len();
    if file_len < 8 { bail!("file is shorter than the 8-byte safetensors header prefix"); }

    let mut prefix = [0u8; 8];
    file.read_exact(&mut prefix)?;
    let header_len = u64::from_le_bytes(prefix);
    if header_len == 0 || header_len > 100_000_000 { bail!("invalid header length: {header_len}"); }
    let data_start = 8u64.checked_add(header_len).context("header offset overflow")?;
    if data_start > file_len { bail!("header extends beyond end of file"); }

    let mut header = vec![0u8; usize::try_from(header_len)?];
    file.read_exact(&mut header)?;
    let value: Value = serde_json::from_slice(&header).context("invalid safetensors JSON header")?;
    let object = value.as_object().context("header root is not an object")?;

    let mut count = 0usize;
    let mut total_bytes = 0u64;
    let mut dtype_counts = BTreeMap::<String, usize>::new();
    let mut ranges = Vec::<(u64, u64, String)>::new();
    let mut largest = Vec::<(u64, String, String)>::new();

    for (name, item) in object {
        if name == "__metadata__" {
            if !item.is_object() { bail!("__metadata__ must be a string-to-string object"); }
            for (key, value) in item.as_object().unwrap() {
                if !value.is_string() { bail!("metadata value for {key} is not a string"); }
            }
            continue;
        }

        let dtype = item.get("dtype").and_then(Value::as_str)
            .with_context(|| format!("{name}: missing or invalid dtype"))?;
        let element_bytes = dtype_bytes(dtype)
            .with_context(|| format!("{name}: unsupported safetensors dtype {dtype}"))?;
        let shape = item.get("shape").and_then(Value::as_array)
            .with_context(|| format!("{name}: missing or invalid shape"))?;
        let mut elements = 1u64;
        for dimension in shape {
            let dimension = dimension.as_u64().with_context(|| format!("{name}: shape contains a negative or non-integer dimension"))?;
            elements = elements.checked_mul(dimension).with_context(|| format!("{name}: shape element count overflow"))?;
        }
        let expected_bytes = elements.checked_mul(element_bytes)
            .with_context(|| format!("{name}: tensor byte size overflow"))?;

        let offsets = item.get("data_offsets").and_then(Value::as_array)
            .with_context(|| format!("{name}: missing data_offsets"))?;
        if offsets.len() != 2 { bail!("{name}: data_offsets must contain exactly two values"); }
        let start = offsets[0].as_u64().with_context(|| format!("{name}: invalid data offset start"))?;
        let end = offsets[1].as_u64().with_context(|| format!("{name}: invalid data offset end"))?;
        if start > end { bail!("{name}: reversed data offsets"); }
        if end - start != expected_bytes {
            bail!("{name}: shape/dtype require {expected_bytes} bytes, but offsets describe {} bytes", end - start);
        }
        let absolute_end = data_start.checked_add(end).context("tensor absolute offset overflow")?;
        if absolute_end > file_len { bail!("{name}: tensor payload extends beyond file"); }

        ranges.push((start, end, name.clone()));
        total_bytes = total_bytes.checked_add(expected_bytes).context("tensor byte count overflow")?;
        *dtype_counts.entry(dtype.to_owned()).or_default() += 1;
        largest.push((expected_bytes, name.clone(), format!("{dtype} {shape:?}")));
        count += 1;
    }

    if count == 0 { bail!("checkpoint contains no tensors"); }
    ranges.sort_by_key(|range| range.0);
    let mut expected_start = 0u64;
    for (start, end, name) in ranges {
        if start != expected_start {
            bail!("{name}: payload ranges are not contiguous; expected offset {expected_start}, found {start}");
        }
        expected_start = end;
    }
    let payload_bytes = file_len - data_start;
    if expected_start != payload_bytes {
        bail!("tensor ranges cover {expected_start} bytes, but file contains {payload_bytes} payload bytes");
    }

    largest.sort_by(|a, b| b.0.cmp(&a.0));
    let dtype_summary = dtype_counts.iter()
        .map(|(dtype, count)| format!("{dtype}: {count}"))
        .collect::<Vec<_>>().join(", ");
    let largest_summary = largest.iter().take(5)
        .map(|(bytes, name, shape)| format!("{name} ({shape}, {:.1} MiB)", *bytes as f64 / 1_048_576.0))
        .collect::<Vec<_>>().join("\n");
    Ok(Inspection {
        tensor_count: count,
        summary: format!(
            "Payload: {:.2} GiB; dtypes: {dtype_summary}\nLargest tensors:\n{largest_summary}",
            total_bytes as f64 / 1_073_741_824.0
        ),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn write_safetensors(path: &Path, header: Value, payload: &[u8]) {
        let bytes = serde_json::to_vec(&header).unwrap();
        let mut file = File::create(path).unwrap();
        file.write_all(&(bytes.len() as u64).to_le_bytes()).unwrap();
        file.write_all(&bytes).unwrap();
        file.write_all(payload).unwrap();
    }

    use std::io::Write;

    #[test]
    fn rejects_too_short_header() {
        let p = std::env::temp_dir().join("h3studio_bad.safetensors");
        std::fs::write(&p, [0u8; 4]).unwrap();
        assert!(inspect(&p).is_err());
        let _ = std::fs::remove_file(p);
    }

    #[test]
    fn validates_shape_dtype_and_payload() {
        let p = std::env::temp_dir().join("h3studio_valid.safetensors");
        write_safetensors(&p, json!({"weight":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}), &[0u8; 8]);
        let result = inspect(&p).unwrap();
        assert_eq!(result.tensor_count, 1);
        assert!(result.summary.contains("F32: 1"));
        let _ = std::fs::remove_file(p);
    }

    #[test]
    fn rejects_shape_payload_mismatch() {
        let p = std::env::temp_dir().join("h3studio_mismatch.safetensors");
        write_safetensors(&p, json!({"weight":{"dtype":"BF16","shape":[4],"data_offsets":[0,4]}}), &[0u8; 4]);
        assert!(inspect(&p).unwrap_err().to_string().contains("require 8 bytes"));
        let _ = std::fs::remove_file(p);
    }

    #[test]
    fn rejects_gapped_or_overlapping_ranges() {
        let p = std::env::temp_dir().join("h3studio_ranges.safetensors");
        write_safetensors(&p, json!({
            "a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},
            "b":{"dtype":"F32","shape":[2],"data_offsets":[4,12]}
        }), &[0u8; 12]);
        assert!(inspect(&p).unwrap_err().to_string().contains("not contiguous"));
        let _ = std::fs::remove_file(p);
    }
}
