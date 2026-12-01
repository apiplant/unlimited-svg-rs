# Release packages

The release workflow builds self-contained CLI archives for Linux x86_64,
Linux ARM64, and Apple Silicon, plus a separate CUDA-enabled Linux x86_64
archive. Each archive contains the `unlimited-svg` binary, this project's
README, and its license; model weights are fetched on first use into the user
cache and are not bundled.

The archives and SHA-256 files are attached to the GitHub release. The binary
can also be installed from source with `cargo install --path .`; builds with
CUDA or Metal use `cargo install --path . --features cuda` or
`cargo install --path . --features metal` on supported hosts.
