//! Hugging Face snapshot download into the per-user model cache.
//!
//! Each file is written to a `.part` sibling and atomically renamed after its
//! response has been fully read. This lets a later run safely resume by
//! skipping completed files after interruption.

use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{bail, Context, Result};

const REPOSITORY: &str = "baidu/Unlimited-SVG";
// Pin the snapshot used for the Rust port so config, tokenizer, index, and
// weights cannot drift independently while the large file is downloading.
const REVISION: &str = "b639846504cd82058351bd2db65da17c4a848b6c";
const BASE_URL: &str = "https://huggingface.co/baidu/Unlimited-SVG/resolve";

/// `$XDG_CACHE_HOME/unlimited-svg-rs/baidu/Unlimited-SVG/<revision>`, or the
/// standard `~/.cache/unlimited-svg-rs/...` fallback.
pub fn cache_dir() -> Option<PathBuf> {
    let base = std::env::var_os("XDG_CACHE_HOME")
        .map(PathBuf::from)
        .filter(|path| path.is_absolute())
        .or_else(|| std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".cache")))?;
    Some(
        base.join("unlimited-svg-rs")
            .join(REPOSITORY)
            .join(REVISION),
    )
}

fn request_file(agent: &ureq::Agent, relative: &str, dest: &Path) -> Result<()> {
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent).with_context(|| format!("creating {}", parent.display()))?;
    }
    let part = dest.with_extension(match dest.extension() {
        Some(extension) => format!("{}.part", extension.to_string_lossy()),
        None => "part".to_owned(),
    });
    let url = format!("{BASE_URL}/{REVISION}/{relative}");
    let mut request = agent.get(&url);
    if let Ok(token) = std::env::var("HF_TOKEN") {
        request = request.set("Authorization", &format!("Bearer {token}"));
    }
    let response = request.call().with_context(|| {
        format!("downloading {relative} from Hugging Face (check network access and HF_TOKEN)")
    })?;
    let expected_len = response
        .header("Content-Length")
        .and_then(|length| length.parse::<u64>().ok());

    eprintln!("  {relative} ...");
    let mut file = File::create(&part).with_context(|| format!("creating {}", part.display()))?;
    let mut reader = response.into_reader();
    let mut buffer = vec![0u8; 1 << 20];
    let mut written = 0u64;
    let mut last_report = 0u64;
    loop {
        let count = reader
            .read(&mut buffer)
            .with_context(|| format!("reading response body for {relative}"))?;
        if count == 0 {
            break;
        }
        file.write_all(&buffer[..count])
            .with_context(|| format!("writing {}", part.display()))?;
        written += count as u64;
        if written - last_report >= 256 * 1024 * 1024 {
            match expected_len {
                Some(total) => eprint!(
                    "\r  {relative}: {:.1}/{:.1} GiB",
                    written as f64 / 2f64.powi(30),
                    total as f64 / 2f64.powi(30)
                ),
                None => eprint!("\r  {relative}: {:.1} GiB", written as f64 / 2f64.powi(30)),
            }
            std::io::stderr().flush().ok();
            last_report = written;
        }
    }
    file.sync_all()
        .with_context(|| format!("syncing {}", part.display()))?;
    drop(file);

    if let Some(expected) = expected_len {
        if written != expected {
            let _ = fs::remove_file(&part);
            bail!(
                "incomplete download of {relative}: received {written} bytes, expected {expected}"
            );
        }
    }
    fs::rename(&part, dest)
        .with_context(|| format!("renaming {} to {}", part.display(), dest.display()))?;
    eprintln!("\r  {relative}: complete ({written} bytes)");
    Ok(())
}

/// Download the model's config, tokenizer, index, and each required weight
/// shard into the shared cache. Existing complete files are retained.
pub fn download_snapshot() -> Result<PathBuf> {
    let directory =
        cache_dir().context("set HOME or an absolute XDG_CACHE_HOME for model caching")?;
    fs::create_dir_all(&directory)
        .with_context(|| format!("creating model cache {}", directory.display()))?;
    if std::env::var_os("UNLIMITED_SVG_OFFLINE").is_some() {
        bail!("UNLIMITED_SVG_OFFLINE is set and the model is not available in the requested directory")
    }

    let agent = ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(30))
        .timeout_read(Duration::from_secs(600))
        .timeout_write(Duration::from_secs(600))
        .build();
    let fixed_files = [
        "config.json",
        "tokenizer.json",
        "model.safetensors.index.json",
    ];
    eprintln!("Fetching {REPOSITORY} into {}", directory.display());
    for relative in fixed_files {
        let dest = directory.join(relative);
        if !dest.is_file() {
            request_file(&agent, relative, &dest)?;
        }
    }

    let index_path = directory.join("model.safetensors.index.json");
    let index: serde_json::Value = serde_json::from_slice(
        &fs::read(&index_path).with_context(|| format!("reading {}", index_path.display()))?,
    )
    .context("parsing model.safetensors.index.json")?;
    let weight_map = index
        .get("weight_map")
        .and_then(serde_json::Value::as_object)
        .context("safetensors index has no weight_map")?;
    let mut shards = weight_map
        .values()
        .filter_map(serde_json::Value::as_str)
        .collect::<Vec<_>>();
    shards.sort_unstable();
    shards.dedup();
    if shards.is_empty() {
        bail!("safetensors index contains no weight shards")
    }
    for shard in shards {
        let dest = directory.join(shard);
        if !dest.is_file() {
            request_file(&agent, shard, &dest)?;
        }
    }
    if !crate::model_path::is_complete_snapshot(&directory) {
        bail!(
            "downloaded files do not form a complete {REPOSITORY} snapshot at revision {REVISION}"
        )
    }
    Ok(directory)
}
