#!/usr/bin/env bash
# Deploy minimal runtime assets from 03_runtime_assets/ into .gitignore'd locations
# so that both the current release branch and any older checked-out Git commit can run.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ASSETS="$REPO_ROOT/03_runtime_assets"

if [ ! -d "$ASSETS" ]; then
  echo "Error: $ASSETS not found. Run this script while checked out on master (release branch)." >&2
  exit 1
fi

echo "[1/4] Deploying OpenNI2 Redist -> camera_input/OpenNI-Linux-x64-2.3/Redist"
mkdir -p "$REPO_ROOT/camera_input/OpenNI-Linux-x64-2.3"
rm -rf "$REPO_ROOT/camera_input/OpenNI-Linux-x64-2.3/Redist"
cp -a "$ASSETS/OpenNI-Linux-x64-2.3/Redist" "$REPO_ROOT/camera_input/OpenNI-Linux-x64-2.3/"

echo "[2/4] Deploying AnyDexRetarget & inspire_hand -> third_party/AnyDexRetarget"
mkdir -p "$REPO_ROOT/third_party"
rm -rf "$REPO_ROOT/third_party/AnyDexRetarget"
cp -a "$ASSETS/AnyDexRetarget" "$REPO_ROOT/third_party/"

echo "[3/4] Deploying RM65-6F meshes -> third_party/rm_models/RM65/urdf/RM65-6F/meshes"
mkdir -p "$REPO_ROOT/third_party/rm_models/RM65/urdf/RM65-6F"
rm -rf "$REPO_ROOT/third_party/rm_models/RM65/urdf/RM65-6F/meshes"
cp -a "$ASSETS/rm_models/RM65/urdf/RM65-6F/meshes" "$REPO_ROOT/third_party/rm_models/RM65/urdf/RM65-6F/"

echo "[4/4] Deploying dual-hand STL assets -> example/scene/rm65_inspire_dual_assets"
mkdir -p "$REPO_ROOT/example/scene"
rm -rf "$REPO_ROOT/example/scene/rm65_inspire_dual_assets"
cp -a "$ASSETS/rm65_inspire_dual_assets" "$REPO_ROOT/example/scene/"

ASSETS_ONLY=0
if [ "${1:-}" = "--assets-only" ]; then
  ASSETS_ONLY=1
fi

if [ "$ASSETS_ONLY" -eq 0 ]; then
  if command -v pip >/dev/null 2>&1; then
    echo "[Pip] Installing editable AnyDexRetarget (no-deps)..."
    pip install --no-deps -e "$REPO_ROOT/third_party/AnyDexRetarget"
  else
    echo "[Tip] Activate conda env vr_teleop and run: pip install --no-deps -e ./third_party/AnyDexRetarget"
  fi
fi

echo ""
echo "Setup complete! Runtime assets are placed in .gitignore'd directories,"
echo "so running 'git checkout <branch-or-commit>' will preserve them across all versions."
