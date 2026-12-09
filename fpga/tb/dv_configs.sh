#!/usr/bin/env bash
# FPGA DV: TB_sienna's pipeline flow on the demo's small int8 configs, each in a private copy of the tree (the tree is never touched).
# Usage: dv_configs.sh "N TILE LANES" ...   (FLOW=pipeline|residual, default pipeline; FMT int8)
set -uo pipefail
ROOT=${ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}; J=$(cd "${SIENNA_JOBS:-$ROOT/../sienna_jobs}" && pwd);  # J: tmpdisk, cmds/xsim_shim, venv312
 FLOW=${FLOW:-pipeline}; FMT=${FMT:-int8}
export TMPDIR=$J/tmpdisk PATH=$J/cmds/xsim_shim:$PATH
for cfg in "$@"; do
  read -r N T L <<< "$cfg"; W=$J/tmpdisk/dv_${FLOW}_${FMT}_N${N}_T${T}_L${L}; rm -rf "$W"; mkdir -p "$W"
  ( cd "$ROOT" && git ls-files --recurse-submodules -z | xargs -0 -I{} cp --parents -P {} "$W"/ 2>/dev/null; true )
  [ -d "$ROOT/models" ] && cp -rn "$ROOT/models" "$W/"
  s=$(date +%s); ( cd "$W" && make "$FLOW" FMT=$FMT N=$N TILE=$T LANES=$L PYTHON=$J/venv312/bin/python > "$W/flow.log" 2>&1 ); rc=$?
  echo "$FMT N$N T$T L$L $FLOW: rc=$rc $(( $(date +%s) - s )) s  $(grep -aE 'Sweep|passed|PASS.*/|FAIL' "$W/flow.log" | sed 's/\x1b\[[0-9;]*m//g' | tail -1 | cut -c1-120)  ($W/flow.log)"
done
