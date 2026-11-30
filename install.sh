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

mkdir -p "$PREFIX"
tar -C "$PREFIX" -xzf "$TMP/$ASSET"

echo "Installed blazingtable ${TAG} -> ${PREFIX}/bin/blazingtable-cli"
if [ "$INSTALL_APP" = "1" ] && [ -d "$PREFIX/share/blazingtable/Blazingtable.app" ]; then
  rm -rf "/Applications/Blazingtable.app"
  cp -R "$PREFIX/share/blazingtable/Blazingtable.app" "/Applications/Blazingtable.app"
  echo "Installed /Applications/Blazingtable.app"
fi

case ":$PATH:" in
  *":$PREFIX/bin:"*) ;;
  *) echo "Note: add $PREFIX/bin to your PATH (e.g. export PATH=\"$PREFIX/bin:\$PATH\")." ;;
esac
