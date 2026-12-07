#!/bin/bash

# Build and install the ELD voxel screensaver, and make Omarchy use it.
# Usage: ./install.sh [--no-hook]   (--no-hook installs the binaries only)

set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"

BIN=$HOME/.local/bin
PROFILE=$HOME/.bash_profile
MENU=$HOME/.config/omarchy/extensions/omarchy-menu.jsonc
BEGIN="# >>> eld-voxels screensaver >>>"
END="# <<< eld-voxels screensaver <<<"

# Fresh Omarchy installs ship without Rust. Use rustup's cargo if it is
# installed but not on PATH yet, otherwise install Arch's rust package.
if ! command -v cargo >/dev/null && [[ -x $HOME/.cargo/bin/cargo ]]; then
  PATH=$HOME/.cargo/bin:$PATH
fi
if ! command -v cargo >/dev/null; then
  echo "cargo not found: installing Rust with pacman (needs sudo)"
  if command -v omarchy-pkg-add >/dev/null; then
    omarchy-pkg-add rust
  else
    sudo pacman -S --needed rust
  fi
fi

# Build with host CPU instructions (AVX2/FMA/NEON) when compiling locally.
RUSTFLAGS="${RUSTFLAGS:--C target-cpu=native}" cargo build --release

install -Dm755 target/release/eld-voxels "$BIN/eld-voxels"
install -Dm755 bin/eld-screensaver "$BIN/eld-screensaver"
install -Dm755 bin/eld-screensaver-launch "$BIN/eld-screensaver-launch"
echo "Installed eld-voxels, eld-screensaver and eld-screensaver-launch to $BIN"

[[ ${1:-} == "--no-hook" ]] && exit 0

# Omarchy's idle service starts the screensaver with
# `bash -lc omarchy-launch-screensaver`. A login-shell function of the same
# name takes precedence over the packaged command, so route it to ours.
touch "$PROFILE"
sed -i "/^$BEGIN\$/,/^$END\$/d" "$PROFILE"
cat >>"$PROFILE" <<HOOK
$BEGIN
# Omarchy's idle service runs \`bash -lc omarchy-launch-screensaver\`: use the ELD voxel screensaver.
omarchy-launch-screensaver() {
  if [[ -x "$BIN/eld-screensaver-launch" ]]; then
    "$BIN/eld-screensaver-launch" "\$@"
  else
    command omarchy-launch-screensaver "\$@"
  fi
}
$END
HOOK
echo "Hooked Omarchy's idle screensaver in $PROFILE"

# Point the menu's System > Screensaver entry at it too.
if [[ ! -f $MENU ]]; then
  mkdir -p "$(dirname "$MENU")"
  if [[ -f /usr/share/omarchy/config/omarchy/extensions/omarchy-menu.jsonc ]]; then
    cp /usr/share/omarchy/config/omarchy/extensions/omarchy-menu.jsonc "$MENU"
  else
    printf '{\n}\n' >"$MENU"
  fi
fi
if ! grep -q "eld-screensaver-launch" "$MENU"; then
  entry="  \"system.screensaver\": {\"icon\":\"󱄄\",\"label\":\"Screensaver\",\"action\":\"$BIN/eld-screensaver-launch force\"},"
  # Insert before the final closing brace.
  last=$(grep -n '^}' "$MENU" | tail -1 | cut -d: -f1)
  sed -i "${last}i\\  // eld-voxels: ELD voxel screensaver\\n$entry" "$MENU"
  echo "Updated System > Screensaver in $MENU"
fi

echo
echo "Preview (terminal): eld-voxels            (n = next act, p = palette, any other key quits)"
echo "Preview (Wayland):  eld-voxels --wayland  (fullscreen native overlay)"
echo "Screensaver:        eld-screensaver-launch force"
