#!/usr/bin/env bash
# SIENNA FPGA build for PYNQ (ZCU104 by default), the MotorFatigueSoC layout: Zynq UltraScale+ PS, AXI DMAs, SIENNA wrapped in AXI.
#
#   build.sh syn     out-of-context synthesis of sienna_top only: its utilization, quickly (EXTRA_GENERICS: parameter overrides)
#   build.sh ooc     out-of-context synthesis of sienna_top alone: utilization and timing at CLK_MHZ, no wrapper or block design
#   build.sh bd      the block design only (project, PS, DMAs, wrapper), validated; open it in the GUI to look at it if wanted
#   build.sh bit     block design, synthesis, implementation, bitstream; copies <OUT>/overlay/sienna.bit and sienna.hwh for PYNQ
#
# Settings (environment): FMT (int8), N (8), TILE (4), LANES (8), INSTANCES (1: sienna_<i> each with its two DMAs and HP port, 1-4),
# CLK_MHZ (100), BOARD (zcu104), JOBS (4), EXTRA_DEFINES (e.g. FPGA_DSP),
# ROOT (the SIENNA tree, default the repository this folder is in), OUT (default runs/<FMT>_N<N>_T<TILE>_L<LANES>_<CLK_MHZ>MHz under this folder).
# The RTL file list comes from ROOT's Makefile (DESIGN_FILES), so the build always takes the same sources as the simulations.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
STEP=${1:-bit}
case $STEP in syn|ooc|bd|bit) ;; *) echo "usage: $0 syn|ooc|bd|bit" >&2; exit 2 ;; esac
export FMT=${FMT:-int8} N=${N:-8} TILE=${TILE:-4} LANES=${LANES:-8} CLK_MHZ=${CLK_MHZ:-100} BOARD=${BOARD:-zcu104} JOBS=${JOBS:-4}
export INSTANCES=${INSTANCES:-1}
ROOT=$(cd "${ROOT:-$HERE/..}" && pwd)
OUT=${OUT:-$HERE/runs/${INSTANCES}x${FMT}_N${N}_T${TILE}_L${LANES}_${CLK_MHZ}MHz}
VIVADO_SETTINGS=${VIVADO_SETTINGS:-$HOME/Xilinx/2025.2/Vivado/settings64.sh}
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)

# The design files, in the Makefile's order, as absolute paths; the include folder for sienna_set_side.svh.
mk=$(mktemp)
trap 'rm -f "$mk"' EXIT
printf 'print-design-files:\n\t@echo $(DESIGN_FILES)\n' > "$mk"
make -s --no-print-directory -C "$ROOT" -f Makefile -f "$mk" print-design-files FMT="$FMT" N="$N" TILE="$TILE" LANES="$LANES" \
  | tr ' ' '\n' | sed '/^$/d' | xargs -n1 realpath > "$OUT/files.f"
echo "$ROOT/src/top" > "$OUT/incdirs.f"
if [ "$STEP" != ooc ] && [ "$STEP" != syn ]; then  # the AXI wrapper: a Verilog-2001 top (a block design module reference can't be SystemVerilog) over an SV core
  for f in "$HERE/rtl/sienna_axi_core.sv" "$HERE/rtl/sienna_axi.v"; do
    [ -f "$f" ] || { echo "missing $f: the AXI wrapper is not written yet (build.sh ooc works without it)" >&2; exit 1; }
    echo "$f" >> "$OUT/files.f"
  done
fi
echo "== $STEP: FMT=$FMT N=$N TILE=$TILE LANES=$LANES ${CLK_MHZ} MHz on $BOARD; $(wc -l < "$OUT/files.f") files from $ROOT"
echo "== head: $(git -C "$ROOT" rev-parse --short HEAD)$(git -C "$ROOT" diff --quiet HEAD -- src GPNAE SystolicMesh 2>/dev/null || echo ' + uncommitted changes')"

# shellcheck disable=SC1090
source "$VIVADO_SETTINGS"
cd "$OUT"
vivado -mode batch -nojournal -log "$OUT/vivado_$STEP.log" -source "$HERE/build.tcl" -tclargs "$STEP" "$OUT"
