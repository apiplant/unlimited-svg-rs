# Generated from packaging/homebrew/unlimited-svg-rs.rb in apiplant/unlimited-svg-rs by the
# release workflow, which fills in the version and checksums and commits the
# result to apiplant/homebrew-tap as Formula/unlimited-svg-rs.rb. Changes belong in
# the source repository: the next release overwrites this file.
class UnlimitedSvgRs < Formula
  desc "Rust (candle) inference for Baidu Unlimited-SVG checkpoints"
  homepage "https://github.com/apiplant/unlimited-svg-rs"
  version "@VERSION@"
  license "MIT"

  # No bottles: the release archives *are* the binaries, so the formula only
  # unpacks what the tagged workflow already built for each platform.
  on_macos do
    on_arm do
      url "https://github.com/apiplant/unlimited-svg-rs/releases/download/v@VERSION@/unlimited-svg-rs-v@VERSION@-aarch64-apple-darwin.tar.gz"
      sha256 "@SHA_MACOS_ARM64@"
    end
  end
  on_linux do
    on_intel do
      url "https://github.com/apiplant/unlimited-svg-rs/releases/download/v@VERSION@/unlimited-svg-rs-v@VERSION@-x86_64-unknown-linux-gnu.tar.gz"
      sha256 "@SHA_LINUX_X86_64@"
    end
    on_arm do
      url "https://github.com/apiplant/unlimited-svg-rs/releases/download/v@VERSION@/unlimited-svg-rs-v@VERSION@-aarch64-unknown-linux-gnu.tar.gz"
      sha256 "@SHA_LINUX_ARM64@"
    end
  end

  def install
    bin.install "unlimited-svg"
    doc.install "README.md", "LICENSE"
  end

  test do
    assert_match version.to_s, shell_output("#{bin}/unlimited-svg --version").split(" ").last
  end
end
