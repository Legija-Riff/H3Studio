use anyhow::{bail, Context, Result};
use serde_json::Value;
use std::{fs::File, io::{Read, Seek, SeekFrom}, path::Path};

#[derive(Debug)]
pub struct Inspection { pub tensor_count: usize, pub summary: String }

/// Reads and validates only the safetensors JSON header and tensor data ranges.
/// It never deserializes or executes tensor payloads.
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
    let mut min_start = u64::MAX;
    let mut max_end = 0u64;
    for (name, item) in object {
        if name == "__metadata__" { continue; }
        let start = item.get("data_offsets").and_then(Value::as_array).and_then(|a| a.first()).and_then(Value::as_u64).with_context(|| format!("{name}: missing data_offsets start"))?;
        let end = item.get("data_offsets").and_then(Value::as_array).and_then(|a| a.get(1)).and_then(Value::as_u64).with_context(|| format!("{name}: missing data_offsets end"))?;
        if start > end { bail!("{name}: reversed data offsets"); }
        let absolute_end = data_start.checked_add(end).context("tensor offset overflow")?;
        if absolute_end > file_len { bail!("{name}: tensor payload extends beyond file"); }
        min_start = min_start.min(start);
        max_end = max_end.max(end);
        total_bytes = total_bytes.checked_add(end - start).context("tensor byte count overflow")?;
        count += 1;
    }
    if count == 0 { bail!("checkpoint contains no tensors"); }
    // Touch the data boundary explicitly; payload bytes are intentionally not loaded.
    file.seek(SeekFrom::Start(data_start))?;
    Ok(Inspection { tensor_count: count, summary: format!("Tensor payload: {:.2} GiB; data range: {}..{} bytes", total_bytes as f64 / 1_073_741_824.0, min_start, max_end) })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn rejects_too_short_header() {
        let p = std::env::temp_dir().join("h3studio_bad.safetensors");
        std::fs::write(&p, [0u8; 4]).unwrap();
        assert!(inspect(&p).is_err());
        let _ = std::fs::remove_file(p);
    }
}
