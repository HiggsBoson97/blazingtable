#!/usr/bin/env sh
set -eu

REPO="HiggsBoson97/blazingtable"
VERSION="${BLAZINGTABLE_VERSION:-latest}"
PREFIX="${PREFIX:-$HOME/.local}"
INSTALL_APP="${INSTALL_APP:-0}"

if [ "$(uname -s)" != "Darwin" ] || [ "$(uname -m)" != "arm64" ]; then
  echo "error: blazingtable requires Apple Silicon macOS (arm64)." >&2
  exit 1
fi

if [ "$VERSION" = "latest" ]; then
  TAG="$(curl -fsSL "https://api.github.com/repos/$REPO/releases/latest" | sed -n 's/.*"tag_name": *"\([^"]*\)".*/\1/p' | head -n 1)"
  if [ -z "$TAG" ]; then
    echo "error: could not resolve latest release tag from GitHub." >&2
    exit 1
  fi
else
  TAG="$VERSION"
fi

ASSET="blazingtable-${TAG}-macos-arm64.tar.gz"
URL="https://github.com/$REPO/releases/download/${TAG}/${ASSET}"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

echo "Downloading blazingtable ${TAG} (macos-arm64)..."
curl -fsSL "$URL" -o "$TMP/$ASSET"

# The release publishes a .sha256 next to the tarball; verify before installing.
if curl -fsSL "${URL}.sha256" -o "$TMP/$ASSET.sha256"; then
  EXPECTED="$(awk '{print $1}' "$TMP/$ASSET.sha256")"
  ACTUAL="$(shasum -a 256 "$TMP/$ASSET" | awk '{print $1}')"
  if [ "$EXPECTED" != "$ACTUAL" ]; then
    echo "error: SHA256 mismatch for $ASSET (expected $EXPECTED, got $ACTUAL)." >&2
    exit 1
  fi
  echo "Verified SHA256: $ACTUAL"
else
  echo "warning: no .sha256 asset published for ${TAG}; skipping verification." >&2
fi

mkdir -p "$PREFIX"
tar -C "$PREFIX" -xzf "$TMP/$ASSET"

echo "Installed blazingtable ${TAG} -> ${PREFIX}/bin/blazingtable"
if [ "$INSTALL_APP" = "1" ] && [ -d "$PREFIX/share/blazingtable/Blazingtable.app" ]; then
  rm -rf "/Applications/Blazingtable.app"
  cp -R "$PREFIX/share/blazingtable/Blazingtable.app" "/Applications/Blazingtable.app"
  echo "Installed /Applications/Blazingtable.app"
fi

case ":$PATH:" in
  *":$PREFIX/bin:"*) ;;
  *) echo "Note: add $PREFIX/bin to your PATH (e.g. export PATH=\"$PREFIX/bin:\$PATH\")." ;;
esac
