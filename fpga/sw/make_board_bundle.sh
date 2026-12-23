#!/usr/bin/env bash
# The ZCU104 bundle: everything SIENNA_demo.ipynb needs on the board, as one tarball laid out the way the notebook expects (~/SIENNA).
#
#   make_board_bundle.sh [OVERLAY_DIR]
#
# OVERLAY_DIR (optional) holds sienna.bit and sienna.hwh from build.sh bit; without it the bundle has no overlay and the run sheet
# says where to put one later. ROOT (default this repository) is the tree the Python models come from: it must be the head the
# bitstream was built from. OUT (default runs/board_bundle) gets sienna_board_<head>.tar.gz.
# The wheels for tflite and flatbuffers (pure Python, needed to read the .tflite file) are included for a board with no internet.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
FPGA=$(cd "$HERE/.." && pwd)
ROOT=$(cd "${ROOT:-$FPGA/..}" && pwd)
OUT=${OUT:-$FPGA/runs/board_bundle}
OVL=${1:-}
PY=${PY:-python3}  # needs pip (it downloads the two wheels)
head=$(git -C "$ROOT" rev-parse --short HEAD)
dirty=$(git -C "$ROOT" diff --quiet HEAD -- scripts GPNAE SystolicMesh 2>/dev/null || echo "+dirty")

stage=$(mktemp -d "${TMPDIR:-/tmp}/sienna_bundle.XXXXXX")
trap 'rm -rf "$stage"' EXIT
S=$stage/SIENNA
mkdir -p "$S/scripts" "$S/GPNAE/scripts" "$S/SystolicMesh/scripts" "$S/models" "$S/fpga/sw" \
         "$S/overlay" "$S/wheels"

cp "$ROOT/scripts/model_runner.py" "$S/scripts/"
cp "$ROOT/GPNAE/scripts/gpnae_model.py" "$ROOT/GPNAE/scripts/gpnae_coef_default.json" "$S/GPNAE/scripts/"
cp "$ROOT/SystolicMesh/scripts/mesh_model.py" "$S/SystolicMesh/scripts/"
# The library's models and format package, under each submodule as in the repository (each model finds its own copy)
for sub in GPNAE SystolicMesh; do
  AL=$sub/commonLib
  mkdir -p "$S/$AL/Arithmetic/models" "$S/$AL/Arithmetic/src/fmt"
  for m in fmt_pkg fpu ipu truth truefn fourstate; do cp "$ROOT/$AL/Arithmetic/models/$m.py" "$S/$AL/Arithmetic/models/"; done
  cp "$ROOT/$AL/Arithmetic/src/fmt/fmt_pkg.sv" "$S/$AL/Arithmetic/src/fmt/"
done
for f in ad01_int8.tflite normal_id_01_00000000_hist_librosa.bin NOTICE LICENSE-Apache-2.0.md; do cp "$ROOT/models/$f" "$S/models/"; done
cp "${DRIVER_DIR:-$HERE}/sienna_pynq.py" "$HERE/SIENNA_demo.ipynb" "$S/fpga/sw/"  # DRIVER_DIR: another kit's driver, for a bitstream whose VERSION this copy does not know
for f in sienna_live.py SIENNA_live.ipynb; do [ -f "${DRIVER_DIR:-$HERE}/$f" ] && cp "${DRIVER_DIR:-$HERE}/$f" "$S/fpga/sw/"; done  # the live monitor
cp "$FPGA/RUN_SHEET.md" "$S/"

if [ -n "$OVL" ]; then
  for f in sienna.bit sienna.hwh; do [ -f "$OVL/$f" ] || { echo "no $OVL/$f" >&2; exit 1; }; cp "$OVL/$f" "$S/overlay/"; done
  R="$OVL/../rpt"  # build.sh bit's reports: the summary card's utilization, timing and Vivado's power estimate
  if [ -f "$R/util.rpt" ] && [ -f "$R/timing.rpt" ]; then
    {
      awk -F'|' '/^\| (CLB LUTs|CLB Registers|DSPs|Block RAM Tile) / {k=$2; gsub(/ +/, " ", k); if (seen[k]++) next; gsub(/ +/, " "); printf " %-16s %s of %s (%s%%)\n", $2, $3, $6, $7}' "$R/util.rpt"
      awk '/Design Timing Summary/{f=1} f && /^ *-?[0-9]+\.[0-9]+ +-?[0-9]/{printf " timing           WNS %s ns, WHS %s ns\n", $1, $5; exit}' "$R/timing.rpt"
      [ -f "$R/power.rpt" ] && awk -F'|' '/Total On-Chip Power \(W\)|Dynamic \(W\)/{gsub(/ +/, " "); printf " %-16s%s W (Vivado estimate)\n", $2, $3}' "$R/power.rpt"
    } | sed 's/  */ /g; s/^ / /' > "$S/overlay/utilization.txt"
    cat "$S/overlay/utilization.txt"
  fi
fi
"$PY" -m pip download -q --no-deps --only-binary=:all: -d "$S/wheels" tflite==2.18.0 flatbuffers==25.12.19

{ echo "SIENNA board bundle"
  echo "made:     $(date -u +%FT%TZ)"
  echo "models:   SIENNA $head$dirty (GPNAE $(git -C "$ROOT/GPNAE" rev-parse --short HEAD), SystolicMesh $(git -C "$ROOT/SystolicMesh" rev-parse --short HEAD))"
  echo "overlay:  ${OVL:-none (copy sienna.bit and sienna.hwh into overlay/)}"
  [ -n "$OVL" ] && (cd "$S/overlay" && sha256sum sienna.bit sienna.hwh)
} > "$S/BUNDLE.txt"

mkdir -p "$OUT"
tgz=$OUT/sienna_board_${head}${dirty}.tar.gz
tar -C "$stage" -czf "$tgz" SIENNA
echo "$tgz ($(du -h "$tgz" | cut -f1))"
