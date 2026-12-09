#!/usr/bin/env bash
# Route the demo build from its placed checkpoint (about 1-2 h) in your own terminal, where nothing stops it for memory:
#   ~/Desktop/SIENNA/sienna_jobs/fpga/route_resume.sh
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=${OUT:-$HERE/runs/demo_f326978_1xint8_N8_T4_L8_100MHz_dsp}
source "${VIVADO_SETTINGS:-$HOME/Xilinx/2025.2/Vivado/settings64.sh}"
cd "$OUT"
vivado -mode batch -nojournal -log "$OUT/vivado_route_resume.log" -source "$HERE/route_resume.tcl" -tclargs "$OUT" "${JOBS:-2}"
ls -la "$OUT/overlay"
