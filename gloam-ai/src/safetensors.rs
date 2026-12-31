//! Minimal safetensors reader/writer (F32) with zero dependencies.
//!
//! Format: 8-byte little-endian header length, a JSON header mapping tensor names to
//! `{"dtype", "shape", "data_offsets"}` (plus an optional `"__metadata__"` string
//! map), then the raw little-endian tensor bytes. Only `F32` is supported, which is
//! what `gloam` models store.

use crate::json::Json;
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, PartialEq)]
pub struct Safetensors {
    pub metadata: BTreeMap<String, String>,
    /// `(name, shape, data)` in header order.
    pub tensors: Vec<(String, Vec<usize>, Vec<f32>)>,
}

/// Serialize tensors and metadata into the safetensors byte layout.
pub fn encode(
    metadata: &BTreeMap<String, String>,
    tensors: &[(String, Vec<usize>, Vec<f32>)],
) -> Result<Vec<u8>, String> {
    let mut header_entries: Vec<(String, Json)> = Vec::new();
    if !metadata.is_empty() {
        header_entries.push((
            "__metadata__".to_owned(),
            Json::Object(metadata.iter().map(|(k, v)| (k.clone(), Json::str(v))).collect()),
        ));
    }
    let mut total_bytes: usize = 0;
    for (name, shape, data) in tensors {
        let expected: usize = shape.iter().product();
        if expected != data.len() {
            return Err(format!(
                "safetensors: tensor '{name}' has shape {shape:?} ({expected} values) but {} values",
                data.len()
            ));
        }
        if name.starts_with("__") {
            return Err(format!("safetensors: tensor name '{name}' is reserved"));
        }
        let start = total_bytes;
        let bytes = data.len() * 4;
        total_bytes += bytes;
        header_entries.push((
            name.clone(),
            Json::object(vec![
                ("dtype", Json::str("F32")),
                (
                    "shape",
                    Json::Array(shape.iter().map(|d| Json::Int(*d as i64)).collect()),
                ),
                (
                    "data_offsets",
                    Json::Array(vec![Json::Int(start as i64), Json::Int(total_bytes as i64)]),
                ),
            ]),
        ));
    }
    let header = Json::Object(header_entries).compact();
    let header_bytes = header.as_bytes();
    let mut out = Vec::with_capacity(8 + header_bytes.len() + total_bytes);
    out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(header_bytes);
    for (_, _, data) in tensors {
        for value in data {
            out.extend_from_slice(&value.to_le_bytes());
        }
    }
    Ok(out)
}

/// Parse safetensors bytes. Rejects other dtypes, out-of-range offsets and overlaps.
pub fn decode(bytes: &[u8]) -> Result<Safetensors, String> {
    if bytes.len() < 8 {
        return Err("safetensors: file is shorter than the 8-byte header length".to_owned());
    }
    let header_len = u64::from_le_bytes(bytes[..8].try_into().expect("8 bytes")) as usize;
    if header_len == 0 || 8 + header_len > bytes.len() {
        return Err(format!(
            "safetensors: header length {header_len} does not fit in {} bytes",
            bytes.len()
        ));
    }
    let header_text = std::str::from_utf8(&bytes[8..8 + header_len])
        .map_err(|_| "safetensors: header is not UTF-8".to_owned())?;
    let header = Json::parse(header_text).map_err(|e| format!("safetensors: invalid header JSON: {e}"))?;
    let entries = header
        .as_object()
        .ok_or("safetensors: header must be a JSON object")?;
    let data = &bytes[8 + header_len..];
    let mut metadata = BTreeMap::new();
    let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
    let mut ranges: Vec<(usize, usize, String)> = Vec::new();
    for (name, entry) in entries {
        if name == "__metadata__" {
            let fields = entry
                .as_object()
                .ok_or("safetensors: '__metadata__' must be an object of strings")?;
            for (key, value) in fields {
                let text = value
                    .as_str()
                    .ok_or_else(|| format!("safetensors: metadata '{key}' must be a string"))?;
                metadata.insert(key.clone(), text.to_owned());
            }
            continue;
        }
        let dtype = entry
            .get("dtype")
            .and_then(Json::as_str)
            .ok_or_else(|| format!("safetensors: tensor '{name}' has no 'dtype'"))?;
        if dtype != "F32" {
            return Err(format!(
                "safetensors: tensor '{name}' has dtype {dtype}; only F32 is supported"
            ));
        }
        let shape: Vec<usize> = entry
            .get("shape")
            .and_then(Json::as_array)
            .ok_or_else(|| format!("safetensors: tensor '{name}' has no 'shape'"))?
            .iter()
            .map(|dim| {
                dim.as_u64()
                    .map(|n| n as usize)
                    .ok_or_else(|| format!("safetensors: tensor '{name}' has a non-integer shape"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let offsets = entry
            .get("data_offsets")
            .and_then(Json::as_array)
            .ok_or_else(|| format!("safetensors: tensor '{name}' has no 'data_offsets'"))?;
        if offsets.len() != 2 {
            return Err(format!("safetensors: tensor '{name}' needs two data offsets"));
        }
        let start = offsets[0]
            .as_u64()
            .ok_or_else(|| format!("safetensors: tensor '{name}' has an invalid start offset"))?
            as usize;
        let end = offsets[1]
            .as_u64()
            .ok_or_else(|| format!("safetensors: tensor '{name}' has an invalid end offset"))?
            as usize;
        if start > end || end > data.len() {
            return Err(format!(
                "safetensors: tensor '{name}' offsets [{start}, {end}] exceed the {}-byte data section",
                data.len()
            ));
        }
        let numel: usize = shape.iter().product();
        if end - start != numel * 4 {
            return Err(format!(
                "safetensors: tensor '{name}' has {} bytes but shape {shape:?} needs {}",
                end - start,
                numel * 4
            ));
        }
        for (other_start, other_end, other_name) in &ranges {
            if start < *other_end && *other_start < end {
                return Err(format!(
                    "safetensors: tensor '{name}' overlaps '{other_name}'"
                ));
            }
        }
        ranges.push((start, end, name.clone()));
        let values: Vec<f32> = data[start..end]
            .chunks_exact(4)
            .map(|chunk| f32::from_le_bytes(chunk.try_into().expect("4 bytes")))
            .collect();
        tensors.push((name.clone(), shape, values));
    }
    Ok(Safetensors { metadata, tensors })
}

pub fn write_bytes(path: &Path, metadata: &BTreeMap<String, String>, tensors: &[(String, Vec<usize>, Vec<f32>)]) -> Result<(), String> {
    let bytes = encode(metadata, tensors)?;
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| format!("cannot create {}: {e}", parent.display()))?;
        }
    }
    fs::write(path, bytes).map_err(|e| format!("cannot write {}: {e}", path.display()))
}

pub fn read_file(path: &Path) -> Result<Safetensors, String> {
    let bytes = fs::read(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    decode(&bytes).map_err(|e| format!("{}: {e}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_tensors_and_metadata() {
        let mut metadata = BTreeMap::new();
        metadata.insert("gloam.model".to_owned(), r#"{"layers":[]}"#.to_owned());
        let tensors = vec![
            ("layer0.w".to_owned(), vec![2, 2], vec![1.0, -2.5, 0.25, 3.0]),
            ("layer0.b".to_owned(), vec![2], vec![0.5, -0.5]),
        ];
        let bytes = encode(&metadata, &tensors).unwrap();
        let header_len = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
        let header = std::str::from_utf8(&bytes[8..8 + header_len]).unwrap();
        assert!(header.contains(r#""dtype":"F32""#), "{header}");
        assert!(header.contains(r#""data_offsets":[0,16]"#), "{header}");
        let parsed = decode(&bytes).unwrap();
        assert_eq!(parsed.metadata, metadata);
        assert_eq!(parsed.tensors, tensors);

        // File helpers.
        let dir = std::env::temp_dir().join(format!("gloam-safetensors-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let path = dir.join("t.safetensors");
        write_bytes(&path, &metadata, &tensors).unwrap();
        let back = read_file(&path).unwrap();
        assert_eq!(back.tensors.len(), 2);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn rejects_bad_input() {
        assert!(decode(b"short").is_err());
        assert!(encode(&BTreeMap::new(), &[("x".to_owned(), vec![2], vec![1.0])]).is_err());
        assert!(encode(&BTreeMap::new(), &[("__metadata__".to_owned(), vec![1], vec![1.0])]).is_err());
        // Wrong dtype in header.
        let header = br#"{"x":{"dtype":"F16","shape":[1],"data_offsets":[0,2]}}"#;
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header);
        bytes.extend_from_slice(&[0u8; 2]);
        assert!(decode(&bytes).unwrap_err().contains("only F32"));
        // Offset beyond data.
        let header = br#"{"x":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#;
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header);
        bytes.extend_from_slice(&[0u8; 4]);
        assert!(decode(&bytes).unwrap_err().contains("exceed"));
        // Overlap.
        let header = br#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"b":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header);
        bytes.extend_from_slice(&[0u8; 4]);
        assert!(decode(&bytes).unwrap_err().contains("overlaps"));
    }
}
