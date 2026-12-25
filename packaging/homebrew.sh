#!/bin/sh
# Writes the Homebrew formula of a release from its SHA256SUMS:   packaging/homebrew.sh v0.1.0 SHA256SUMS > weightswarm.rb
# For a tap of the project's own (a repository named homebrew-tap, folder Formula):   brew install RebornBeat/tap/weightswarm
set -eu
tag=$1 sums=$2
sha() { awk -v f="weightswarm-$tag-$1.tar.gz" '$2 == f || $2 == "*" f { print $1 }' "$sums" | grep . || { echo "no checksum for $1" >&2; exit 1; }; }
url="https://github.com/RebornBeat/WeightSwarm/releases/download/$tag/weightswarm-$tag"
am=$(sha aarch64-apple-darwin) im=$(sha x86_64-apple-darwin) al=$(sha aarch64-unknown-linux-gnu) il=$(sha x86_64-unknown-linux-gnu)
cat <<END
class Weightswarm < Formula
  desc "Open model weights from a network of their users, for the programs you already use"
  homepage "https://github.com/RebornBeat/WeightSwarm"
  version "${tag#v}"
  license "MIT"

  on_macos do
    on_arm do
      url "$url-aarch64-apple-darwin.tar.gz"
      sha256 "$am"
    end
    on_intel do
      url "$url-x86_64-apple-darwin.tar.gz"
      sha256 "$im"
    end
  end
  on_linux do
    on_arm do
      url "$url-aarch64-unknown-linux-gnu.tar.gz"
      sha256 "$al"
    end
    on_intel do
      url "$url-x86_64-unknown-linux-gnu.tar.gz"
      sha256 "$il"
    end
  end

  def install
    bin.install "weightswarm"
    lib.install Dir["lib/*"]
    include.install Dir["include/*"]
    doc.install "README.md", "LICENSE"
  end

  service do
    run [opt_bin/"weightswarm", "node", "--gateway", "127.0.0.1:7448"]
    keep_alive true
    log_path var/"log/weightswarm.log"
    error_log_path var/"log/weightswarm.log"
  end

  test do
    system bin/"weightswarm", "--home", testpath, "status"
  end
end
END
