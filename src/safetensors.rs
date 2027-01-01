use anyhow::{bail, Context, Result};
use memmap2::{Mmap, MmapOptions};
use serde_json::Value;
use std::{collections::{BTreeMap, BTreeSet, HashMap}, fs::File, io::{Read, Write}, path::{Path, PathBuf}};

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<u64>,
    pub start: u64,
    pub end: u64,
}

#[derive(Debug)]
pub struct Inspection {
    pub tensor_count: usize,
    pub summary: String,
    pub data_start: u64,
    pub tensors: Vec<TensorInfo>,
    pub metadata: BTreeMap<String, String>,
}

pub struct MappedSafetensors {
    map: Mmap,
    data_start: usize,
    tensors: HashMap<String, TensorInfo>,
    metadata: BTreeMap<String, String>,
    summary: String,
}

fn tensor_payload_bytes(dtype: &str, elements: u64) -> Option<u64> {
    match dtype {
        // Safetensors F4 stores two 4-bit values per byte.
        "F4" => elements.checked_add(1).map(|count| count / 2),
        "BOOL" | "U8" | "I8" | "F8_E4M3" | "F8_E5M2" | "F8_E4M3FN"
        | "F8_E4M3FNUZ" | "F8_E4M3B11FNUZ" | "F8_E5M2FNUZ" | "F8_E8M0" => Some(elements),
        "F16" | "BF16" | "I16" | "U16" => elements.checked_mul(2),
        "F32" | "I32" | "U32" => elements.checked_mul(4),
        "F64" | "I64" | "U64" => elements.checked_mul(8),
        _ => None,
    }
}

/// Validates the safetensors header, shapes, dtypes, and every payload range.
/// Tensor payload bytes are never deserialized, executed, or copied into memory.
pub fn inspect(path: &Path) -> Result<Inspection> {
    let mut file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    inspect_file(&mut file)
}

fn inspect_file(file: &mut File) -> Result<Inspection> {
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
    let mut tensors = Vec::<TensorInfo>::new();
    let mut metadata = BTreeMap::<String, String>::new();

    for (name, item) in object {
        if name == "__metadata__" {
            let values = item.as_object().context("__metadata__ must be a string-to-string object")?;
            for (key, value) in values {
                let value = value.as_str().with_context(|| format!("metadata value for {key} is not a string"))?;
                metadata.insert(key.clone(), value.to_owned());
            }
            continue;
        }

        let dtype = item.get("dtype").and_then(Value::as_str)
            .with_context(|| format!("{name}: missing or invalid dtype"))?;
        if tensor_payload_bytes(dtype, 0).is_none() {
            bail!("{name}: unsupported safetensors dtype {dtype}");
        }
        let shape_json = item.get("shape").and_then(Value::as_array)
            .with_context(|| format!("{name}: missing or invalid shape"))?;
        let mut shape = Vec::with_capacity(shape_json.len());
        let mut elements = 1u64;
        for dimension in shape_json {
            let dimension = dimension.as_u64().with_context(|| format!("{name}: shape contains a negative or non-integer dimension"))?;
            elements = elements.checked_mul(dimension).with_context(|| format!("{name}: shape element count overflow"))?;
            shape.push(dimension);
        }
        let expected_bytes = tensor_payload_bytes(dtype, elements)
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
        tensors.push(TensorInfo { name: name.clone(), dtype: dtype.to_owned(), shape, start, end });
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
        data_start,
        tensors,
        metadata,
        summary: format!(
            "Payload: {:.2} GiB; dtypes: {dtype_summary}\nLargest tensors:\n{largest_summary}",
            total_bytes as f64 / 1_073_741_824.0
        ),
    })
}

/// A zero-copy index over one checkpoint file or every safetensors shard in a directory.
/// Each shard remains memory-mapped independently; tensor payloads are not concatenated in RAM.
pub struct MappedSafetensorsSet {
    shards: Vec<MappedSafetensors>,
    tensor_to_shard: HashMap<String, usize>,
    tensor_names: Vec<String>,
    metadata: BTreeMap<String, String>,
    summary: String,
}

impl MappedSafetensorsSet {
    fn indexed_shards(directory: &Path) -> Result<Option<Vec<PathBuf>>> {
        let mut indexes = std::fs::read_dir(directory)
            .with_context(|| format!("listing checkpoint directory {}", directory.display()))?
            .filter_map(|entry| entry.ok().map(|entry| entry.path()))
            .filter(|candidate| candidate.is_file() && candidate.file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.to_ascii_lowercase().ends_with(".safetensors.index.json")))
            .collect::<Vec<_>>();
        indexes.sort_by_key(|path| {
            if path.file_name().and_then(|name| name.to_str()) == Some("model.safetensors.index.json") { 0 } else { 1 }
        });
        let Some(index_path) = indexes.first() else { return Ok(None); };
        let index: Value = serde_json::from_slice(
            &std::fs::read(index_path).with_context(|| format!("reading shard index {}", index_path.display()))?
        ).with_context(|| format!("parsing shard index {}", index_path.display()))?;
        let weight_map = index.get("weight_map").and_then(Value::as_object)
            .with_context(|| format!("{} has no object-valued weight_map", index_path.display()))?;
        let mut names = BTreeSet::new();
        for (tensor, value) in weight_map {
            let name = value.as_str().with_context(|| format!("shard index entry '{tensor}' is not a filename"))?;
            let relative = Path::new(name);
            if relative.components().count() != 1 || relative.file_name().and_then(|part| part.to_str()) != Some(name) {
                bail!("shard index entry '{tensor}' contains an unsafe or nested filename: {name}");
            }
            names.insert(name.to_owned());
        }
        if names.is_empty() { bail!("shard index {} contains no tensor entries", index_path.display()); }
        let mut paths = Vec::with_capacity(names.len());
        for name in names {
            let shard = directory.join(&name);
            if !shard.is_file() { bail!("shard index {} references missing file {}", index_path.display(), shard.display()); }
            paths.push(shard);
        }
        Ok(Some(paths))
    }

    pub fn open(path: &Path) -> Result<Self> {
        let mut paths: Vec<PathBuf> = if path.is_file() {
            let parent = path.parent().filter(|parent| !parent.as_os_str().is_empty()).unwrap_or(Path::new("."));
            match Self::indexed_shards(parent)? {
                Some(indexed) if indexed.iter().any(|shard| shard.file_name() == path.file_name()) => indexed,
                _ => vec![path.to_path_buf()],
            }
        } else if path.is_dir() {
            if let Some(indexed) = Self::indexed_shards(path)? {
                indexed
            } else {
                let mut files = std::fs::read_dir(path)
                    .with_context(|| format!("listing checkpoint directory {}", path.display()))?
                    .filter_map(|entry| entry.ok().map(|entry| entry.path()))
                    .filter(|candidate| {
                        candidate.is_file() && candidate.extension()
                            .and_then(|extension| extension.to_str())
                            .map(|extension| extension.eq_ignore_ascii_case("safetensors") || extension.eq_ignore_ascii_case("sft"))
                            .unwrap_or(false)
                    })
                    .collect::<Vec<_>>();
                files.sort();

                // WanGP stores the transformer and VAEs as separate checkpoint files
                // in the same ckpts/minimax_h3 directory. Never merge every file:
                // VAE decoder tensors can share names across VAE variants and are not
                // transformer shards. Prefer the unique file that actually contains
                // H3 transformer anchor tensors. Multi-file transformer shards require
                // an index so we cannot silently merge unrelated variants.
                let mut transformer_files = Vec::new();
                for candidate in &files {
                    let inspection = inspect(candidate).with_context(|| format!("inspecting checkpoint candidate {}", candidate.display()))?;
                    let is_transformer = inspection.tensors.iter().any(|tensor| {
                        let name = tensor.name.as_str();
                        [
                            "blocks.0.norm1.weight",
                            "transformer_blocks.0.norm1.weight",
                            "video_patch_proj.weight",
                            "time_embedder.proj_in.weight",
                            "time_embedder.linear_1.weight",
                        ].iter().any(|anchor| name == *anchor || name.ends_with(&format!(".{anchor}")))
                    });
                    if is_transformer { transformer_files.push(candidate.clone()); }
                }
                match transformer_files.len() {
                    1 => transformer_files,
                    n if n > 1 => {
                        bail!("{} contains {n} separate H3 transformer checkpoint candidates but no .safetensors.index.json; select one transformer file or provide its shard index. Candidates: {}",
                            path.display(), transformer_files.iter().map(|p| p.file_name().unwrap_or_default().to_string_lossy()).collect::<Vec<_>>().join(", "));
                    }
                    _ => files,
                }
            }
        } else {
            bail!("checkpoint path is neither a file nor a directory: {}", path.display());
        };
        paths.sort();
        if paths.is_empty() {
            bail!("no .safetensors or .sft files found in {}", path.display());
        }

        let mut shards = Vec::with_capacity(paths.len());
        let mut tensor_to_shard = HashMap::new();
        let mut tensor_names = Vec::new();
        let mut metadata = BTreeMap::new();
        let mut summaries = Vec::with_capacity(paths.len());
        for shard_path in &paths {
            let shard = MappedSafetensors::open(shard_path)?;
            let shard_index = shards.len();
            for name in shard.tensor_names() {
                if tensor_to_shard.insert(name.to_owned(), shard_index).is_some() {
                    bail!("duplicate tensor name '{name}' appears in more than one checkpoint shard");
                }
                tensor_names.push(name.to_owned());
            }
            for (key, value) in shard.metadata() {
                if let Some(existing) = metadata.get(key) {
                    if existing != value {
                        bail!("checkpoint shard metadata conflict for '{key}': '{existing}' versus '{value}'");
                    }
                } else {
                    metadata.insert(key.clone(), value.clone());
                }
            }
            summaries.push(format!("{}: {} tensors", shard_path.file_name().unwrap_or_default().to_string_lossy(), shard.tensor_count()));
            shards.push(shard);
        }
        tensor_names.sort();
        let tensor_count = tensor_names.len();
        let summary = format!(
            "Shards: {} | Tensors: {}\n{}",
            shards.len(),
            tensor_count,
            summaries.join("\n")
        );
        Ok(Self { shards, tensor_to_shard, tensor_names, metadata, summary })
    }

    pub fn shard_count(&self) -> usize { self.shards.len() }
    pub fn tensor_count(&self) -> usize { self.tensor_names.len() }
    pub fn summary(&self) -> &str { &self.summary }

    pub fn metadata(&self) -> &BTreeMap<String, String> { &self.metadata }

    pub fn tensor_info(&self, name: &str) -> Option<&TensorInfo> {
        let shard = *self.tensor_to_shard.get(name)?;
        self.shards.get(shard)?.tensor_info(name)
    }

    pub fn tensor_names(&self) -> impl Iterator<Item = &str> {
        self.tensor_names.iter().map(String::as_str)
    }

    /// Produces a bounded structural index for checkpoint diagnostics. This reads
    /// metadata only; tensor payloads remain memory-mapped and are not copied.
    pub fn diagnostic_report(&self, limit: usize) -> String {
        let mut dtype_counts = BTreeMap::<String, usize>::new();
        let mut prefixes = BTreeMap::<String, usize>::new();
        for name in &self.tensor_names {
            if let Some(info) = self.tensor_info(name) {
                *dtype_counts.entry(info.dtype.clone()).or_default() += 1;
            }
            let prefix = name.split('.').take(2).collect::<Vec<_>>().join(".");
            *prefixes.entry(prefix).or_default() += 1;
        }
        let mut output = format!("TENSOR INDEX DIAGNOSTICS\\nTotal tensors: {}\\nDtypes: {}\\nTop-level prefixes: {}\\n",
            self.tensor_count(),
            dtype_counts.iter().map(|(dtype, count)| format!("{dtype}={count}")).collect::<Vec<_>>().join(", "),
            prefixes.iter().rev().take(12).map(|(prefix, count)| format!("{prefix}={count}")).collect::<Vec<_>>().join(", "));
        output.push_str(&format!("Safetensors metadata: {}\\n", if self.metadata.is_empty() { "none".to_owned() } else { self.metadata.iter().map(|(key, value)| format!("{key}={value}")).collect::<Vec<_>>().join("; ") }));
        output.push_str("Key samples (name | dtype | shape):\\n");
        for name in self.tensor_names.iter().take(limit) {
            if let Some(info) = self.tensor_info(name) {
                output.push_str(&format!("{} | {} | {:?}\\n", info.name, info.dtype, info.shape));
            }
        }
        let anchors = [
            "blocks.0.norm1.weight", "blocks.0.attn.qkv_proj.weight",
            "blocks.0.adaln_proj.linear.weight", "adaln_t_table",
            "transformer_blocks.0.norm1.weight", "video_patch_proj.weight",
            "audio_patch_proj.weight", "time_embedder.proj_in.weight",
            "token_refiner.blocks.0.norm1.weight",
        ];
        output.push_str("Known anchor matches:\\n");
        for anchor in anchors {
            match self.find_unique_tensor_suffix(anchor) {
                Ok(name) => output.push_str(&format!("FOUND {anchor}: {name}\\n")),
                Err(error) if error.to_string().contains("multiple tensors") => output.push_str(&format!("AMBIGUOUS {anchor}\\n")),
                Err(_) => output.push_str(&format!("NOT FOUND {anchor}\\n")),
            }
        }
        output
    }

    /// Finds exactly one tensor whose full name equals `suffix` or ends in `.{suffix}`.
    /// This supports checkpoint-wide model prefixes without silently choosing among matches.
    pub fn find_unique_tensor_suffix(&self, suffix: &str) -> Result<&str> {
        let mut matches = self.tensor_names.iter()
            .filter(|name| name.as_str() == suffix || name.ends_with(&format!(".{suffix}")));
        let first = matches.next().map(String::as_str)
            .ok_or_else(|| anyhow::anyhow!("checkpoint has no tensor matching suffix '{suffix}'"))?;
        if matches.next().is_some() {
            anyhow::bail!("checkpoint has multiple tensors matching suffix '{suffix}'; refusing an ambiguous lookup");
        }
        Ok(first)
    }

    pub fn tensor_bytes(&self, name: &str) -> Result<&[u8]> {
        let shard = *self.tensor_to_shard.get(name)
            .with_context(|| format!("tensor {name} does not exist in the mapped checkpoint set"))?;
        self.shards[shard].tensor_bytes(name)
    }
}

impl MappedSafetensors {
    /// Maps a validated checkpoint into virtual memory. Payload pages are faulted in by the OS only when accessed.
    pub fn open(path: &Path) -> Result<Self> {
        let mut file = File::open(path).with_context(|| format!("opening for memory mapping {}", path.display()))?;
        let inspection = inspect_file(&mut file)?;
        let map = unsafe { MmapOptions::new().map(&file) }
            .with_context(|| format!("memory-mapping {}", path.display()))?;
        if map.len() as u64 != file.metadata()?.len() {
            bail!("checkpoint size changed while it was being opened");
        }
        let data_start = usize::try_from(inspection.data_start).context("safetensors data offset exceeds address space")?;
        let summary = inspection.summary.clone();
        let tensors = inspection.tensors.into_iter()
            .map(|tensor| (tensor.name.clone(), tensor))
            .collect();
        Ok(Self { map, data_start, tensors, metadata: inspection.metadata, summary })
    }

    pub fn tensor_count(&self) -> usize { self.tensors.len() }

    pub fn summary(&self) -> &str { &self.summary }

    pub fn metadata(&self) -> &BTreeMap<String, String> { &self.metadata }

    pub fn tensor_info(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.get(name)
    }

    pub fn tensor_names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    /// Returns a zero-copy view into the memory-mapped tensor payload.
    pub fn tensor_bytes(&self, name: &str) -> Result<&[u8]> {
        let tensor = self.tensors.get(name).with_context(|| format!("tensor {name} does not exist"))?;
        let start = self.data_start.checked_add(usize::try_from(tensor.start)?)
            .context("tensor start offset overflow")?;
        let end = self.data_start.checked_add(usize::try_from(tensor.end)?)
            .context("tensor end offset overflow")?;
        self.map.get(start..end).with_context(|| format!("tensor {name} is outside the mapped file"))
    }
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
        write_safetensors(&p, json!({"weight":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}), &[1,2,3,4,5,6,7,8]);
        let result = inspect(&p).unwrap();
        assert_eq!(result.tensor_count, 1);
        assert!(result.summary.contains("F32: 1"));
        let mapped = MappedSafetensors::open(&p).unwrap();
        assert_eq!(mapped.tensor_info("weight").unwrap().shape, vec![2]);
        assert_eq!(mapped.tensor_bytes("weight").unwrap(), &[1,2,3,4,5,6,7,8]);
        drop(mapped);
        let _ = std::fs::remove_file(p);
    }

    #[test]
    fn validates_fp8_variants_and_packed_f4_payloads() {
        let p = std::env::temp_dir().join("h3studio_fp8_f4.safetensors");
        write_safetensors(&p, json!({
            "fp8":{"dtype":"F8_E4M3FNUZ","shape":[4],"data_offsets":[0,4]},
            "f4":{"dtype":"F4","shape":[3],"data_offsets":[4,6]}
        }), &[0u8; 6]);
        let result = inspect(&p).unwrap();
        assert_eq!(result.tensor_count, 2);
        assert!(result.summary.contains("F8_E4M3FNUZ: 1"));
        assert!(result.summary.contains("F4: 1"));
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


#[cfg(test)]
mod shard_set_tests {
    use super::*;
    use serde_json::json;

    fn write_safetensors(path: &Path, header: Value, payload: &[u8]) {
        let bytes = serde_json::to_vec(&header).unwrap();
        let mut file = File::create(path).unwrap();
        file.write_all(&(bytes.len() as u64).to_le_bytes()).unwrap();
        file.write_all(&bytes).unwrap();
        file.write_all(payload).unwrap();
    }

    #[test]
    fn maps_multiple_shards_without_merging_payloads() {
        let directory = std::env::temp_dir().join(format!("h3studio_shard_set_{}", std::process::id()));
        std::fs::create_dir_all(&directory).unwrap();
        let first = directory.join("model-00001-of-00002.safetensors");
        let second = directory.join("model-00002-of-00002.safetensors");
        write_safetensors(&first, json!({"layer0.weight":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}}), &[1,2]);
        write_safetensors(&second, json!({"layer1.weight":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}}), &[3,4]);

        let mapped = MappedSafetensorsSet::open(&directory).unwrap();
        assert_eq!(mapped.shard_count(), 2);
        assert_eq!(mapped.tensor_count(), 2);
        assert_eq!(mapped.tensor_info("layer1.weight").unwrap().dtype, "BF16");
        assert_eq!(mapped.tensor_bytes("layer0.weight").unwrap(), &[1,2]);
        assert_eq!(mapped.tensor_bytes("layer1.weight").unwrap(), &[3,4]);
        assert_eq!(mapped.find_unique_tensor_suffix("layer0.weight").unwrap(), "layer0.weight");
        drop(mapped);
        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn selecting_one_indexed_shard_maps_only_the_manifest_shards() {
        let directory = std::env::temp_dir().join(format!("h3studio_indexed_shards_{}", std::process::id()));
        std::fs::create_dir_all(&directory).unwrap();
        let first = directory.join("model-00001-of-00002.safetensors");
        let second = directory.join("model-00002-of-00002.safetensors");
        let unrelated = directory.join("adapter.safetensors");
        write_safetensors(&first, json!({"layer0.weight":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}}), &[1,2]);
        write_safetensors(&second, json!({"layer1.weight":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}}), &[3,4]);
        write_safetensors(&unrelated, json!({"layer0.weight":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}}), &[5,6]);
        std::fs::write(directory.join("model.safetensors.index.json"), serde_json::to_vec(&json!({
            "weight_map": {
                "layer0.weight": "model-00001-of-00002.safetensors",
                "layer1.weight": "model-00002-of-00002.safetensors"
            }
        })).unwrap()).unwrap();

        let mapped = MappedSafetensorsSet::open(&first).unwrap();
        assert_eq!(mapped.shard_count(), 2);
        assert_eq!(mapped.tensor_count(), 2);
        assert_eq!(mapped.tensor_bytes("layer1.weight").unwrap(), &[3,4]);
        drop(mapped);
        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn selects_transformer_and_ignores_separate_wangp_vae_files() {
        let directory = std::env::temp_dir().join(format!("h3studio_wangp_components_{}", std::process::id()));
        std::fs::create_dir_all(&directory).unwrap();
        let transformer = directory.join("minimax_h3_transformer.safetensors");
        let vae_a = directory.join("minimax_h3_video_vae_fp16.safetensors");
        let vae_b = directory.join("minimax_h3_video_vae_int8.safetensors");
        write_safetensors(&transformer, json!({
            "blocks.0.norm1.weight":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]},
            "video_patch_proj.weight":{"dtype":"BF16","shape":[1],"data_offsets":[2,4]}
        }), &[1,2,3,4]);
        let duplicate_decoder = json!({"decoder.transformer_blocks.5.ff.w2.weight_scale":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}});
        write_safetensors(&vae_a, duplicate_decoder.clone(), &[1,2,3,4]);
        write_safetensors(&vae_b, duplicate_decoder, &[5,6,7,8]);

        let mapped = MappedSafetensorsSet::open(&directory).unwrap();
        assert_eq!(mapped.shard_count(), 1);
        assert_eq!(mapped.tensor_count(), 2);
        assert!(mapped.tensor_info("blocks.0.norm1.weight").is_some());
        assert!(mapped.tensor_info("decoder.transformer_blocks.5.ff.w2.weight_scale").is_none());
        drop(mapped);
        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn rejects_duplicate_tensor_names_across_shards() {
        let directory = std::env::temp_dir().join(format!("h3studio_duplicate_shards_{}", std::process::id()));
        std::fs::create_dir_all(&directory).unwrap();
        let first = directory.join("a.safetensors");
        let second = directory.join("b.safetensors");
        let header = json!({"same.weight":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}});
        write_safetensors(&first, header.clone(), &[1,2]);
        write_safetensors(&second, header, &[3,4]);
        let error = MappedSafetensorsSet::open(&directory).err().unwrap();
        assert!(error.to_string().contains("duplicate tensor name"));
        std::fs::remove_dir_all(directory).unwrap();
    }
}
