# Release packages

A tag `vX.Y.Z` builds and publishes the CLI archives, Debian packages, and
Arch package from the same commit. Archives include the binary, README, and
license; model weights download on first run and are stored in the user's
cache.

## Release assets

| Platform | Artifact |
| --- | --- |
| Linux x86_64 | CPU archive and `.deb`; CPU Arch package |
| Linux aarch64 | CPU archive and `.deb` |
| macOS Apple Silicon | Metal archive |
| Linux x86_64 with NVIDIA GPU | CUDA 12.1 archive and `.deb` |

Every archive and package has a `.sha256` file. The CUDA `.deb` requires the
NVIDIA driver and `cuda-libraries-12-1` from NVIDIA's CUDA repository. The
CUDA archive also needs the CUDA 12.1 runtime libraries. The CPU Arch package
is published to the shared signed pacman repository; no CUDA Arch package is
built because the rolling Arch CUDA sonames do not match the pinned CUDA 12.1
build.

## Install

### Homebrew

Supported on Apple Silicon macOS and Linux x86_64/aarch64:

```sh
brew tap apiplant/tap
brew install apiplant/tap/unlimited-svg-rs
```

### Debian and Ubuntu

The CPU package is published to the shared signed apt repository. Add it once:

```sh
curl -sSfL https://apt.apiplant.com/apiplant-archive-keyring.gpg | sudo tee /usr/share/keyrings/apiplant.gpg > /dev/null
echo "deb [signed-by=/usr/share/keyrings/apiplant.gpg] https://apt.apiplant.com stable main" | sudo tee /etc/apt/sources.list.d/apiplant.list > /dev/null
sudo apt update && sudo apt install unlimited-svg-rs
```

To install a release package directly, use `sudo dpkg -i unlimited-svg-rs_<version>-1_amd64.deb` (or `_arm64.deb`). The CUDA variant is `unlimited-svg-rs-cuda_<version>-1_amd64.deb` and requires the NVIDIA driver and CUDA 12.1 runtime packages to be available from apt.

### Arch Linux

The CPU package is published to the signed shared repository at
`apiplant.github.io/pacman`. Add the repository once:

```sh
curl -sSfL https://apiplant.github.io/pacman/apiplant.gpg -o /tmp/apiplant.gpg
keyid=$(gpg --show-keys --with-colons /tmp/apiplant.gpg | awk -F: '/^pub:/ { print $5; exit }') && sudo pacman-key --add /tmp/apiplant.gpg && sudo pacman-key --finger "$keyid" && sudo pacman-key --lsign-key "$keyid"
printf '\n[apiplant]\nSigLevel = Required DatabaseOptional\nServer = https://apiplant.github.io/pacman/$arch\n' | sudo tee -a /etc/pacman.conf > /dev/null
sudo pacman -Sy unlimited-svg-rs
```

### GitHub release archives

Download the archive for your platform from the [GitHub releases](https://github.com/apiplant/unlimited-svg-rs/releases) page, verify its `.sha256` file, then run `unlimited-svg`. The CUDA archive is named `unlimited-svg-rs-cuda-<tag>-x86_64-unknown-linux-gnu.tar.gz`.

## Build from source

```sh
cargo install --git https://github.com/apiplant/unlimited-svg-rs --tag v0.1.1 unlimited-svg-rs
```

To compile the CUDA backend from source, add `--features cuda`. On Apple
Silicon, add `--features metal`.

The release workflow updates `apiplant/homebrew-tap`, `apiplant/apt`, and
`apiplant/pacman` using the shared publishing secrets synchronized from
`gliner-rs`. It publishes binary artifacts and does not publish this crate to
crates.io; the currently shared crates.io token is scoped to `gliner-rs`.
