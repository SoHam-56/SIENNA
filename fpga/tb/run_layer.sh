#!/usr/bin/env bash
# Runs SIENNA's own layer flows on the AXI wrapper: a private copy of the tree with testbenches/top/TB_sienna.sv replaced by
# TB_sienna_axi.sv and sienna_axi_core.sv added to the design, so the flows' Python checks (bit-exact goldens, int8 stage gates,
# coefficient images, credits) judge sienna_top behind AXI unchanged. The tree itself is never touched.
#
#   run_layer.sh gemm      regression.py --action gemm (QUICK=1: --quick)
#   run_layer.sh residual  regression.py --action residual --tflite (no --mid-reset: the wrapper owns sienna_top's reset)
#   run_layer.sh tflite    model_runner.py --action tflite (int8)
#
# Settings (environment): FMT (int8), N (8), TILE (4), LANES (8), INSTANCES (1: TB_AXI_INSTANCES, instances sharing each layer), DRIVER (0;
# 1: the PYNQ driver's packing checked against the bench's on every job), DEFINES (space-separated defines for the build, e.g. FPGA_DSP:
# the bitstream's DSP products; the copy's directory gets them as a suffix),
# ROOT (default this repository), SIENNA_JOBS (the jobs folder: tmpdisk, cmds/xsim_shim, venv312; default ../sienna_jobs beside the repository),
# PYTHON (its venv312), SIM (xsim through cmds/xsim_shim, the default; verilator for the real one).
# Logs and the copy go under sienna_jobs/tmpdisk/axi_<flow>_<config>/; the copy is kept for a look at a failure.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "${ROOT:-$HERE/../..}" && pwd)
J=$(cd "${SIENNA_JOBS:-$ROOT/../sienna_jobs}" && pwd)
FLOW=${1:?usage: run_layer.sh gemm|residual|tflite}
FMT=${FMT:-int8} N=${N:-8} TILE=${TILE:-4} LANES=${LANES:-8} INSTANCES=${INSTANCES:-1}
PYTHON=${PYTHON:-$J/venv312/bin/python}
DEFINES=${DEFINES:-}
TAG=axi_${FLOW}_${FMT}_N${N}_T${TILE}_L${LANES}_K${INSTANCES}$(for d in $DEFINES; do printf _%s "$d"; done)
WORK=$J/tmpdisk/$TAG
rm -rf "$WORK"
mkdir -p "$WORK"

# The copy: every tracked file of the tree and its submodules as they are on disk now (uncommitted edits included), as a regression point copies.
( cd "$ROOT" && git ls-files --recurse-submodules -z | xargs -0 -I{} cp --parents -P {} "$WORK"/ 2>/dev/null || true )
for d in models; do [ -d "$ROOT/$d" ] && cp -rn "$ROOT/$d" "$WORK/" ; done  # model inputs the flows read but git does not hold
cp "$HERE/TB_sienna_axi.sv" "$WORK/testbenches/top/TB_sienna.sv"
cp "$HERE/../rtl/sienna_axi_core.sv" "$WORK/src/top/sienna_axi_core.sv"
sed -i 's|^\ttop/sienna_top.sv \\$|\ttop/sienna_top.sv \\\n\ttop/sienna_axi_core.sv \\|' "$WORK/Makefile"
grep -q 'top/sienna_axi_core.sv' "$WORK/Makefile" || { echo "could not add sienna_axi_core.sv to the copy's TOP_FILES" >&2; exit 1; }

# DRIVER=1: every layer job also goes through the PYNQ driver's packing (sw/sienna_pynq.py StimLayer), which the bench checks word for
# word against its own before running it (+axi_stim).
if [ "${DRIVER:-0}" = 1 ]; then
  cp "$HERE/../sw/sienna_pynq.py" "$WORK/scripts/sienna_pynq.py"
  python3 - "$WORK/scripts/model_runner.py" <<'PY'
import sys
p = sys.argv[1]; s = open(p).read()
a = '        dump = [f"+dump={df}"] if int8 else []\n'
b = a + ('        if os.environ.get("SIENNA_AXI_STIM"):  # run_layer.sh DRIVER=1: the PYNQ driver packs the same job; the bench compares\n'
         '            import sienna_pynq\n'
         '            stim = sienna_pynq.StimLayer(self.fmt_name, N, self.lanes, self.T, self.work, int(os.environ.get("SIENNA_AXI_INSTANCES", "1")))\n'
         '            plusargs = (*plusargs, f"+axi_stim={stim.write(job, tag)}")\n')
assert s.count(a) == 1, "model_runner.run_job changed: the DRIVER hook needs updating"
open(p, "w").write(s.replace(a, b))
PY
  export SIENNA_AXI_STIM=1 SIENNA_AXI_INSTANCES=$INSTANCES
fi
# INSTANCES > 1: each instance refuses its own 4 writes while busy (lanes_refused), so the copy's gates expect 4 per instance.
if [ "$INSTANCES" -gt 1 ]; then
  python3 - "$WORK/regression.py" "$INSTANCES" <<'PY2'
import sys
p, k = sys.argv[1], int(sys.argv[2]); s = open(p).read()
a = "t == 4 and rf == 4"
assert s.count(a) == 2, "regression.py's busy-write gates changed: the INSTANCES hook needs updating"
open(p, "w").write(s.replace(a, f"t == {4 * k} and rf == {4 * k}"))
PY2
fi
export TMPDIR=$J/tmpdisk
# RTL whose pooling lanes put out their own blocks (per-lane activation banks): the core reports it and the bench reorders (as build.tcl)
grep -q G_ACT_LANES "$ROOT/src/pipeline/sienna_pipe.sv" && DEFINES="$DEFINES SIENNA_LANE_BLOCKS"
export EXTRA_FLAGS="-DTB_AXI_INSTANCES=$INSTANCES$(for d in $DEFINES; do printf ' -D%s' "$d"; done)"
if [ "${SIM:-xsim}" = xsim ]; then export PATH=$J/cmds/xsim_shim:$PATH; fi
cd "$WORK"
echo "== $FLOW on the AXI wrapper: FMT=$FMT N=$N TILE=$TILE LANES=$LANES instances=$INSTANCES defines=[${DEFINES}] (${EXTRA_FLAGS}), copy of $(git -C "$ROOT" rev-parse --short HEAD) in $WORK"
case $FLOW in
  gemm)     cmd=("$PYTHON" regression.py --action gemm --n "$N" --tile "$TILE" --lanes "$LANES" --format "$FMT" ${QUICK:+--quick}) ;;
  residual) cmd=("$PYTHON" regression.py --action residual --n "$N" --tile "$TILE" --lanes "$LANES" --tflite) ;;
  tflite)   cmd=("$PYTHON" scripts/model_runner.py --action tflite --n "$N" --tile-size "$TILE" --lanes "$LANES") ;;
  *) echo "flow $FLOW: gemm, residual or tflite" >&2; exit 2 ;;
esac
export FMT N TILE LANES
set +e
"${cmd[@]}" > "$WORK/flow.log" 2>&1
rc=$?
set -e
tail -25 "$WORK/flow.log"
echo "== $FLOW exit $rc; whole log: $WORK/flow.log"
exit $rc
