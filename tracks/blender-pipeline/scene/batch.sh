#!/usr/bin/env bash
# Paired long-tail scenes: for each seed, the long-tail version and its in-context control.
# The seed also sets the background product layout (pairs share it). Check pairs with
# pairs_report.py before using them.
# batch.sh <arm.json> <out_dir> <samples> <seed>...
# Light cycles day / evening / night by seed. Each scene: export -> MuJoCo settle -> render the
# robot cameras -> target-visibility metrics -> calibrated distortion. Outputs <out_dir>/s<seed>_<variant>/{workspace,wrist}.png
set -euo pipefail
ARM=$1 OUT=$2 SPP=$3
shift 3
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../../.." && pwd)
BLENDER=${BLENDER:-/data/tools/blender/blender-5.3.1-linux-x64/blender}
LIGHTS=(day evening night)
for seed in "$@"; do
  light=${LIGHTS[$((seed % 3))]}
  for swap in 0 1; do
    d="$OUT/s${seed}_$([ "$swap" = 1 ] && echo incontext || echo longtail)"
    mkdir -p "$d"
    opts=(lt_k=-1 "lt_seed=$seed" "swap=$swap" "light=$light" views=robot)
    "$BLENDER" -b --factory-startup -P "$HERE/kitchen_counter.py" -- "$ARM" "$d" "${opts[@]}" \
      stage=export > "$d/export.log" 2>&1
    (cd "$REPO" && uv run python -I "$HERE/settle.py" "$d/phys.json" "$d/poses.json") \
      > "$d/settle.log"
    "$BLENDER" -b --factory-startup -P "$HERE/kitchen_counter.py" -- "$ARM" "$d" "$SPP" \
      "${opts[@]}" "poses=$d/poses.json" > "$d/render.log" 2>&1
    "$BLENDER" -b "$d/kitchen.blend" -P "$HERE/scene_metrics.py" -- "$d/scene_meta.json" \
      > "$d/metrics.log" 2>&1
    for cam in workspace wrist; do
      (cd "$REPO" && uv run python -I "$HERE/sensor.py" "$d/kitchen_${cam}_cam.png" \
        "config/camera_intrinsics/$cam.yaml" "$d/$cam.png") > /dev/null
    done
    echo "$d light=$light $(grep -c "LONGTAIL {" "$d/export.log") objects," \
      "$(grep -c ESCAPED "$d/settle.log" || true) escaped"
  done
done
