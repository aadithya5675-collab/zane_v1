#!/usr/bin/env bash
# The autonomy scoreboard: the 2026 arena, headless, over several seeds, with
# the rover's own code; the judge's verdict for each run in one table.
#
#   bash ~/zane_sim/tools/arena_batch.sh [options] SEED [SEED ...]
#     --set node.param=value[,...]   trial parameters for every run (sim.launch.py set:=)
#     --tag NAME                     label for this batch (default: the --set text or 'baseline')
#     --cpu                          render on the CPU (llvmpipe) -- when WSL's GPU device is lost
#     --timeout S                    simulated seconds per run (default 240)
#     --launch ARG:=VALUE            extra sim.launch.py argument (repeatable), e.g. hazards:=oracle
#     --shadows                      keep the sun's shadows (off by default here: see arena._shadows)
#
# Results: ~/zane_sim/runs/batch_<time>_<tag>/results.csv, one folder per run
# (report.json, path.csv, run.png, the merged parameters), and a summary.
# (no set -u: ROS setup scripts read unset variables)
SET=''; TAG=''; CPU=0; TIMEOUT=240; SEEDS=(); EXTRA=(); SHADOWS=0
while [ $# -gt 0 ]; do
  case "$1" in
    --set) SET="$2"; shift 2 ;;
    --tag) TAG="$2"; shift 2 ;;
    --cpu) CPU=1; shift ;;
    --shadows) SHADOWS=1; shift ;;
    --timeout) TIMEOUT="$2"; shift 2 ;;
    --launch) EXTRA+=("$2"); shift 2 ;;
    *) SEEDS+=("$1"); shift ;;
  esac
done
[ ${#SEEDS[@]} -gt 0 ] || { echo "usage: arena_batch.sh [--set p=v] [--tag t] [--cpu] SEED ..." >&2; exit 2; }
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/env.sh" >/dev/null 2>&1
if [ $CPU = 1 ]; then
  export GALLIUM_DRIVER=llvmpipe LIBGL_ALWAYS_SOFTWARE=1
  unset MESA_D3D12_DEFAULT_ADAPTER_NAME
fi
[ $SHADOWS = 1 ] || export ZANE_ARENA_SHADOWS=0
[ -n "$TAG" ] || TAG=${SET:-baseline}
SAFE=$(echo "$TAG" | tr -c 'A-Za-z0-9._-' '_')
OUT=$HOME/zane_sim/runs/batch_$(date +%Y%m%d_%H%M%S)_$SAFE
mkdir -p "$OUT"
echo "batch $OUT: ${#SEEDS[@]} runs, set:=${SET:-none}"
echo "seed,tag,result,time_s,left_start_s,excavation_s,rock_contacts,crater_crossings,other_contacts,points,front_to_board_m,min_rock_m,path_m,wall_s" > "$OUT/results.csv"
for seed in "${SEEDS[@]}"; do
  dir=$OUT/seed$seed
  bash "$HERE/kill_all.sh" >/dev/null 2>&1
  ros2 launch zane_gazebo sim.launch.py world:=arena seed:="$seed" gui:=false \
      run_dir:="$dir" timeout:="$TIMEOUT" ${SET:+set:="$SET"} "${EXTRA[@]}" > "$OUT/seed$seed.log" 2>&1 &
  t0=$(date +%s)
  while [ ! -f "$dir/report.json" ]; do
    sleep 3
    if grep -q "process has died" "$OUT/seed$seed.log" 2>/dev/null; then
      echo "seed $seed: a process died -- $(grep -m1 'process has died' "$OUT/seed$seed.log" | cut -c1-120)"
      break
    fi
    [ $(( $(date +%s) - t0 )) -gt $(( TIMEOUT * 6 )) ] && { echo "seed $seed: wall-clock limit"; break; }
  done
  sleep 2
  bash "$HERE/kill_all.sh" >/dev/null 2>&1
  wait 2>/dev/null
  python3 - "$dir" "$seed" "$TAG" $(( $(date +%s) - t0 )) >> "$OUT/results.csv" <<'PY'
import json, os, sys
d, seed, tag, wall = sys.argv[1:]
try:
    r = json.load(open(os.path.join(d, 'report.json')))
except OSError:
    print(f'{seed},{tag},no_report,,,,,,,,,,,{wall}')
    sys.exit()
c = r.get('competition', {})
rocks = {k: v for k, v in r.get('closest_m', {}).items() if k.startswith('rock')}
print(','.join(str(v) for v in (
    seed, tag, r['result'], r['time_s'], c.get('left_start_s'), c.get('entered_excavation_s'),
    len(c.get('rock_contacts', [])), len(c.get('crater_crossings', [])),
    sum(len(v) if isinstance(v, list) else 1 for v in c.get('other_contacts', {}).values()),
    c.get('travel_automation_points'), r.get('front_to_board_m'),
    min(rocks.values()) if rocks else '', r.get('path_length_m'), wall)))
PY
  echo "RESULT $(tail -1 "$OUT/results.csv")"
done
python3 - "$OUT/results.csv" <<'PY'
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1])))
pts = [int(r['points']) for r in rows if r['points'] not in ('', 'None')]
ok = sum(1 for r in rows if r['excavation_s'] not in ('', 'None'))
print(f"SUMMARY {rows[0]['tag'] if rows else ''}: {len(rows)} runs, reached the excavation zone {ok}/{len(rows)}, "
      f"points {sum(pts)}/{300 * len(rows)} (mean {sum(pts) / max(len(rows), 1):.0f}), "
      f"rock contacts {sum(int(r['rock_contacts'] or 0) for r in rows)}, "
      f"crater crossings {sum(int(r['crater_crossings'] or 0) for r in rows)}")
PY
echo "BATCH_DONE $OUT"
