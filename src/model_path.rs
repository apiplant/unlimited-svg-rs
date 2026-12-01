//! Resolves explicit snapshots, a local `weights/` folder, or the Hugging
//! Face cache, in that order.

use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};

pub fn is_complete_snapshot(path: &Path) -> bool {
    if !path.join("config.json").is_file() || !path.join("tokenizer.json").is_file() {
        return false;
    }
    let index_path = path.join("model.safetensors.index.json");
    if !index_path.is_file() {
        return path.join("model.safetensors").is_file();
    }
    let Ok(bytes) = std::fs::read(index_path) else {
        return false;
    };
    let Ok(index) = serde_json::from_slice::<serde_json::Value>(&bytes) else {
        return false;
    };
    let Some(map) = index
        .get("weight_map")
        .and_then(serde_json::Value::as_object)
    else {
        return false;
    };
    let mut shards = map
        .values()
        .filter_map(serde_json::Value::as_str)
        .collect::<Vec<_>>();
    shards.sort_unstable();
    shards.dedup();
    if shards.is_empty() {
        return false;
    }
    let mut total_bytes = 0u64;
    for shard in shards {
        let Ok(metadata) = std::fs::metadata(path.join(shard)) else {
            return false;
        };
        if !metadata.is_file() {
            return false;
        }
        let Some(next_total) = total_bytes.checked_add(metadata.len()) else {
            return false;
        };
        total_bytes = next_total;
    }
    // Safetensors files include a header in addition to the tensor payload, so
    // their aggregate file size must be at least the index's tensor byte size.
    let expected_tensor_bytes = index
        .get("metadata")
        .and_then(|metadata| metadata.get("total_size"))
        .and_then(serde_json::Value::as_u64);
    expected_tensor_bytes.is_none_or(|expected| total_bytes >= expected)
}

pub fn resolve(explicit: Option<PathBuf>) -> Result<PathBuf> {
    if let Some(path) = explicit {
        if !is_complete_snapshot(&path) {
            bail!(
                "{} is not a complete Unlimited-SVG snapshot",
                path.display()
            );
        }
        return Ok(path);
    }

    let local = PathBuf::from("weights");
    if is_complete_snapshot(&local) {
        return Ok(local);
    }
    let cached = crate::download::cache_dir().context("no model cache directory available")?;
    if is_complete_snapshot(&cached) {
        return Ok(cached);
    }
    crate::download::download_snapshot()
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::is_complete_snapshot;

    #[test]
    fn snapshot_requires_all_shards_and_payload_size() {
        let directory = tempfile::tempdir().unwrap();
        fs::write(directory.path().join("config.json"), "{}").unwrap();
        fs::write(directory.path().join("tokenizer.json"), "{}").unwrap();
        fs::write(
            directory.path().join("model.safetensors.index.json"),
            r#"{"metadata":{"total_size":4},"weight_map":{"a":"part-1.safetensors","b":"part-2.safetensors"}}"#,
        )
        .unwrap();
        fs::write(directory.path().join("part-1.safetensors"), [1, 2]).unwrap();
        assert!(!is_complete_snapshot(directory.path()));
        fs::write(directory.path().join("part-2.safetensors"), [3, 4]).unwrap();
        assert!(is_complete_snapshot(directory.path()));
    }
}
