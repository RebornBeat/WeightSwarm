#!/bin/sh
# Installs the newest WeightSwarm release for this user, after comparing it with its published checksum.
#
#   curl -fsSL https://raw.githubusercontent.com/RebornBeat/WeightSwarm/main/packaging/install.sh | sh
#
# WEIGHTSWARM_VERSION=v0.1.0   this version instead of the newest
# WEIGHTSWARM_BIN=/usr/local/bin   where to put the program (default: ~/.local/bin)
# WEIGHTSWARM_BASE=URL   another place that holds the release files
set -eu

repo="https://github.com/RebornBeat/WeightSwarm"
bin="${WEIGHTSWARM_BIN:-$HOME/.local/bin}"
fail() { echo "install: $*" >&2; exit 1; }
for need in curl tar; do command -v "$need" >/dev/null || fail "$need is needed"; done

case "$(uname -s)-$(uname -m)" in
  Linux-x86_64 | Linux-amd64) target=x86_64-unknown-linux-gnu ;;
  Linux-aarch64 | Linux-arm64) target=aarch64-unknown-linux-gnu ;;
  Darwin-arm64) target=aarch64-apple-darwin ;;
  Darwin-x86_64) target=x86_64-apple-darwin ;;
  *) fail "there is no build for $(uname -s) $(uname -m); build it: cargo install --locked --git $repo ws-cli" ;;
esac

version="${WEIGHTSWARM_VERSION:-}"
if [ -z "$version" ]; then
  # the newest release's address ends in its tag
  version=$(curl -fsSLI -o /dev/null -w '%{url_effective}' "$repo/releases/latest" | sed 's#.*/##')
  case "$version" in v[0-9]*) ;; *) fail "no release was found at $repo/releases" ;; esac
fi
base="${WEIGHTSWARM_BASE:-$repo/releases/download/$version}"
name="weightswarm-$version-$target"

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT INT TERM
echo "fetching    $name"
curl -fsSL "$base/$name.tar.gz" -o "$tmp/$name.tar.gz" || fail "$base/$name.tar.gz could not be fetched"
curl -fsSL "$base/SHA256SUMS" -o "$tmp/SHA256SUMS" || fail "the checksums could not be fetched"
want=$(awk -v f="$name.tar.gz" '$2 == f || $2 == "*" f { print $1 }' "$tmp/SHA256SUMS")
if command -v sha256sum >/dev/null; then got=$(sha256sum "$tmp/$name.tar.gz"); else got=$(shasum -a 256 "$tmp/$name.tar.gz"); fi
got=${got%% *}
[ -n "$want" ] && [ "$want" = "$got" ] || fail "the file does not match its checksum; nothing was installed"

tar -xzf "$tmp/$name.tar.gz" -C "$tmp"
mkdir -p "$bin"
# to a new name first, so that a running program is not written over
cp "$tmp/$name/weightswarm" "$bin/.weightswarm.new"
chmod 755 "$bin/.weightswarm.new"
"$bin/.weightswarm.new" --version >/dev/null 2>&1 || { rm -f "$bin/.weightswarm.new"; fail "the program does not run on this system (it needs glibc 2.35 or newer on Linux)"; }
mv "$bin/.weightswarm.new" "$bin/weightswarm"
echo "installed   $bin/weightswarm ($("$bin/weightswarm" --version))"
case ":$PATH:" in *":$bin:"*) ;; *) echo "note        $bin is not in your PATH: export PATH=\"$bin:\$PATH\"" ;; esac
cat <<'END'

  weightswarm doctor                              look at this machine
  weightswarm node --gateway 127.0.0.1:7448       run a node that Ollama, llama.cpp and others can ask

A node holds up to 20 GB for others and joins Pirate Face's torrents, whose peers see your address.
  weightswarm settings --hold 0 --torrents off    turns both off
END
