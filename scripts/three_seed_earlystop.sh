#!/bin/bash
# Early stopping chosen on three seeds instead of one, for a dataset whose early-stopping selection
# run exists for seed 0 alone (MovieLens-1M, where one run takes seven hours on a laptop CPU):
#
#   JOBS=4 scripts/three_seed_earlystop.sh ml-1m               # on a machine with many cores
#   DEVICE=cuda JOBS=3 scripts/three_seed_earlystop.sh ml-1m   # on a GPU machine
#
# 1. The early-stopping selection runs of seeds 1 and 2, side by side.
# 2. What was decided with seed 0 alone is moved to runs/aside/<dataset>-earlystop-one-seed/, its
#    paths listed in MOVED.txt there: the mixtures of the early-stopping model (their weights were
#    chosen on the selection run of seed 0) and, when the number of epochs or the shrink factor
#    changes with three seeds, the retrained early-stopping runs and their ablations (the recipe
#    reports them STALE).
# 3. The recipe again: the retrained runs and the mixtures, then the ablations of ABLATION_SEEDS
#    (default 0 1 2), JOBS trainings at a time (default 4), each with its share of the cores.
# 4. The learned gate on the chosen fusion model, with and without the confidence features.
#
# Finished runs are skipped and unfinished ones go on from their last epoch, so the script can be
# started again after an interruption; step 2 happens once (runs/aside/<...>/DONE says it did).
cd "$(dirname "$0")/.." || exit 1
dataset=$1
p=$dataset-chrono
runs=${COLDREC_RUNS:-runs}
aside=$runs/aside/$dataset-earlystop-one-seed
logs=$runs/logs
jobs=${JOBS:-4}
cores=${CORES:-$(nproc 2>/dev/null || sysctl -n hw.ncpu)}
mkdir -p "$logs" "$aside"
stamp() { echo "== $*  $(date -u +%H:%M:%S)"; }

stamp "1. selection runs of seeds 1 and 2 ($cores cores)"
JOBS=2 OMP_NUM_THREADS=$((cores / 2)) ABLATION_SEEDS= scripts/run_recipe.sh "$dataset" 0 1 2 > "$logs/$p-three-seeds-1.txt" 2>&1
for seed in 1 2; do
  if [ ! -f "$runs/select/$p-fusion-earlystop-s$seed/metrics.json" ]; then echo "FAILED selection run of seed $seed"; exit 1; fi
done

move() {  # move runs/NAME to the aside folder
  [ -e "$runs/$1" ] || return 0
  mkdir -p "$aside/$(dirname "$1")"
  mv "$runs/$1" "$aside/$1" && echo "$1" >> "$aside/MOVED.txt" && echo "moved $1"
}
if [ ! -f "$aside/DONE" ]; then
  stamp "2. moving aside what seed 0 alone decided"
  # One pass with every seed and no ablations, to learn which retrained runs are now STALE.
  JOBS=$jobs OMP_NUM_THREADS=$((cores / jobs)) ABLATION_SEEDS= \
    scripts/run_recipe.sh "$dataset" 0 1 2 > "$logs/$p-three-seeds-2.txt" 2>&1
  stale=$(awk '/^STALE/ {print $2}' "$logs/$p-three-seeds-2.txt" | sed 's/,$//')
  for name in $stale; do move "$name"; done
  if echo "$stale" | grep -q "^$p-fusion-earlystop-s"; then
    for dir in "$runs/$p"-fusion-earlystop-no*-s*; do [ -e "$dir" ] && move "$(basename "$dir")"; done
  fi
  for dir in "$runs/$p"-gate-earlystop-s* "$runs/$p"-gate-earlystop-plain-s* "$runs/$p"-gate-learned-earlystop*-s*; do
    [ -e "$dir" ] && move "$(basename "$dir")"
  done
  touch "$aside/DONE"
fi

stamp "3. retrained runs and mixtures, then the ablations, $jobs at a time"
JOBS=$jobs OMP_NUM_THREADS=$((cores / jobs)) ABLATION_SEEDS=${ABLATION_SEEDS-0 1 2} \
  scripts/run_recipe.sh "$dataset" 0 1 2 > "$logs/$p-three-seeds-3.txt" 2>&1
grep '^STALE\|^FAILED' "$logs/$p-three-seeds-3.txt" && echo "(see above: some runs were not redone)"

stamp "4. the learned gate"
regime=$(cat "$runs/$p-regime")
selection=$(cat "$runs/$p-regime-selection")
shrink=$(grep "^chosen among .*$selection" "$logs/$p-three-seeds-3.txt" | tail -1 | awk '{print $NF}')
variant=${regime#fusion}
for conf in "" --without-confidence; do
  name=$p-gate-learned$variant${conf:+-noconf}
  if [ -f "$runs/$name-s0/metrics.json" ]; then echo "skip $name (done)"; continue; fi
  uv run python -m coldrec.gate "$dataset" --fusion "$regime" --select-fusion "$selection" --shrink "$shrink" $conf \
    > "$logs/$dataset-gate-learned${conf:+-noconf}.log" 2>&1 || echo "FAILED $name"
done
stamp "done: regime $regime, shrink $shrink"
