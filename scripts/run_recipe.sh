#!/bin/bash
# The current recipe on one dataset, for one or more seeds:
#
#   scripts/run_recipe.sh beauty 0 1 2
#   ES_SEEDS=0 ABLATION_SEEDS=0 scripts/run_recipe.sh ml-1m 0 1 2
#   TEXT_ENCODER=intfloat/e5-base-v2 COLDREC_RUNS=runs/encoders/e5-base ABLATION_SEEDS= scripts/run_recipe.sh beauty 0 1 2
#
# Models, on the chronological split with the next-day objective:
#   id                  SASRec with ID embeddings only, trained the standard way
#   id-pop              id with a popularity term on its scores, log p + beta log(1 + count)
#                       (coldrec.combine --popularity)
#   fusion              the proposed model: text + count + ID item vectors, the text-similarity path
#                       with a query that follows the most recent items, ID dropout and history
#                       replay, trained in one pass over the examples in time order. Neither what
#                       the model is given about an item nor the weights it is scored with then
#                       come from after the interactions it is asked to predict
#   fusion-random       the same model with the examples in a random order, still one epoch
#   fusion-earlystop    the same model in a random order, in batches of 512, for as many epochs as
#                       validation keeps improving
#   gate                id and the fusion model of the chosen regime combined: each item's score
#                       mixes the two models' probabilities with a weight that depends on the item's
#                       count (coldrec.combine); gate-random or gate-earlystop after that regime
#   gate-plain          the same with one weight for every item
#   <fusion>-noshrink   the chosen fusion model ranking without the shrink factor on the trained
#                       part of the scores (no training: coldrec.train --rescore)
#   <fusion>-noid       ... without any ID embedding
#   <fusion>-noenc      ... without the Transformer
#   <fusion>-noskip     ... without the text-similarity path
#   <fusion>-noreplay   ... trained against the end-of-training catalog (its inputs look ahead)
#
# As a system in production would be, every model is retrained on training + validation before it
# predicts the test period, which then starts right after its training data. Its settings are
# chosen first, on selection runs (runs/select/) that train on the training period alone and are
# scored on the validation period right after it; the test set plays no part. coldrec.choose reads
# those runs. For fusion that happens in three steps, each with its shrink factor: first its text
# query (how fast it forgets older items, --text-decay, and whether it also looks for the item
# closest to one recent item, --text-nearest), then, with that query, its training (replay lag,
# model size, dropout), and last its training regime. How the samples and the targets are
# distributed differs between datasets, so the regime too is chosen on validation, among one pass
# in time order, one pass in a random order, and early stopping. Each regime is also retrained
# with its own number of epochs and factor, for comparison. The ID-only SASRec keeps the number of
# epochs its selection run stopped at. The weights of gate, and beta of id-pop, are chosen with the
# selection runs of id and of the chosen fusion. The ablations take everything from the chosen
# fusion. The regime is written to runs/<dataset>-chrono-regime, where coldrec.plots reads it.
#
# ES_SEEDS lists the seeds with early-stopping selection runs and ABLATION_SEEDS those with
# ablations (both default to all seeds; ABLATION_SEEDS set but empty skips the ablations); on
# MovieLens-1M an early-stopping run takes seven hours. TEXT_ENCODER replaces the sentence encoder
# of the item texts, with the weight of the text similarity starting where it gives that encoder's
# text the pull the default weight gives the default encoder's (--text-scale-matched), and
# COLDREC_RUNS the folder of the runs (default runs/), so that the recipe can be repeated with
# another encoder next to the main one. DEVICE (default cpu) is passed to every run, e.g. cuda on a
# GPU machine; the option check ignores it, as it does not change what a run computes. JOBS (default 1)
# trainings run side by side, on a machine with cores to spare (give each its share of them with
# OMP_NUM_THREADS); the recipe waits for them before every step that reads their results.
# The baselines that need no sequence model run once, also retrained (coldrec.baselines --refit).
# Finished runs are skipped and an unfinished run goes on from the checkpoint of its last epoch, so
# an interrupted batch can be restarted. A finished run that was made
# with other options than the recipe now asks for, because a choice changed, is reported as STALE
# and left as it is: move it out of runs/ to have it rerun. Logs go to runs/logs/; print the
# tables with
#   uv run python -m coldrec.report --prefix beauty-chrono
#   uv run python -m coldrec.report --prefix select/beauty-chrono --part val
cd "$(dirname "$0")/.." || exit 1
dataset="$1"; shift
seeds=("$@")
es_seeds=(${ES_SEEDS:-${seeds[@]}})
ablation_seeds=(${ABLATION_SEEDS-${seeds[@]}})
runs=${COLDREC_RUNS:-runs}
export COLDREC_RUNS=$runs
text=()     # for every run with a text path
matched=()  # for the fusion model alone
if [ -n "$TEXT_ENCODER" ]; then text=(--text-encoder "$TEXT_ENCODER"); matched=(--text-scale-matched); fi
mkdir -p "$runs/logs"
p="$dataset-chrono"
device=${DEVICE:-cpu}
jobs_max=${JOBS:-1}
pids=()  # the trainings running in the background
common=(--dataset "$dataset" --protocol chrono --objective next-day --select ndcg@10 --device "$device")
model=(--tower sum --id-dropout 0.2 --ema 0.99 "${text[@]}" "${matched[@]}")
fusion=("${model[@]}" --text-skip --replay-days 70)
factors=(--shrink 1 2 0.5 0.25)
# Candidate text queries of the fusion model, from the plain mean of the history to the most elaborate.
query_names=(decay1 decay0.85 decay0.7 decay0.5 decay0.7-near5 decay0.5-near5)
query_options=("--text-decay 1" "--text-decay 0.85" "--text-decay 0.7" "--text-decay 0.5"
               "--text-decay 0.7 --text-nearest 5" "--text-decay 0.5 --text-nearest 5")
# Candidate trainings of the fusion model, from the plainest.
train_names=(lag70 dim128 drop0.2 drop0.2-dim128)
train_options=("--replay-lag 70" "--dim 128" "--dropout 0.2" "--dropout 0.2 --dim 128")
# Candidate training regimes, from the plainest; the query and training are chosen with the first.
regime_names=(fusion fusion-random fusion-earlystop)
regime_options=("--time-order --batch-size 128 --epochs 1" "--batch-size 128 --epochs 1" "--batch-size 512")
first_regime=(${regime_options[0]})

# run NAME OPTIONS...: train the run NAME, unless it is finished.
run() {
  local name="$1"; shift
  local log="$runs/logs/${name//\//-}.log" changed
  if [ -f "$runs/$name/metrics.json" ]; then
    if changed=$(uv run python -m coldrec.train "${common[@]}" --run-name "$name" "$@" --check-done 2>&1); then
      echo "skip $name (done)"
    else
      echo "STALE $name, made with other options: $changed"
    fi
    return
  fi
  if [ "$jobs_max" -le 1 ]; then train "$name" "$log" "$@"; return; fi
  slot
  train "$name" "$log" "$@" &
  pids+=($!)
}

# train NAME LOG OPTIONS...: train the run NAME, whatever is there.
train() {
  local name="$1" log="$2"; shift 2
  echo "start $name  $(date +%H:%M:%S)"
  uv run python -m coldrec.train "${common[@]}" --run-name "$name" "$@" > "$log" 2>&1 \
    || echo "FAILED $name (see $log)"
}

# slot: wait until fewer than JOBS trainings run in the background.
slot() {
  local alive pid
  while :; do
    alive=()
    for pid in "${pids[@]}"; do kill -0 "$pid" 2>/dev/null && alive+=("$pid"); done
    pids=("${alive[@]}")
    [ "${#pids[@]}" -lt "$jobs_max" ] && return
    sleep 20
  done
}

# settle: wait for every training in the background to finish.
settle() {
  wait
  pids=()
}

# rescore NAME SOURCE: the model of the finished run SOURCE ranking without the shrink factor.
rescore() {
  local name="$1" source="$2" log="$runs/logs/${1//\//-}.log"
  if [ -f "$runs/$name/metrics.json" ]; then echo "skip $name (done)"; return; fi
  echo "start $name  $(date +%H:%M:%S)"
  uv run python -m coldrec.train --rescore "$source" --shrink 1 --run-name "$name" > "$log" 2>&1 \
    || echo "FAILED $name (see $log)"
}

# combined NAME OPTIONS...: coldrec.combine with these options for every seed, unless NAME is finished.
combined() {
  local name="$1"; shift
  settle
  if [ -f "$runs/$name-s${seeds[0]}/metrics.json" ]; then echo "skip $name (done)"; return; fi
  echo "start $name  $(date +%H:%M:%S)"
  uv run python -m coldrec.combine "$dataset" --seeds "${seeds[@]}" "$@" > "$runs/logs/$name.log" 2>&1 \
    || echo "FAILED $name (see $runs/logs/$name.log)"
}

# chosen CANDIDATE...: the options that the selection runs picked, in the array `picked`, and the
# matching options of the retrained runs (--refit-epochs N --shrink F) in the array `refit`. A
# candidate is the name of a model's selection runs, optionally followed by = and the options
# that set it apart.
chosen() {
  settle
  picked=($(uv run python -m coldrec.choose "$@" 2>> "$runs/logs/select-$p-chosen.log"))
  if [ ${#picked[@]} -eq 0 ]; then echo "FAILED to choose among $* (see $runs/logs/select-$p-chosen.log)"; return 1; fi
  local n=${#picked[@]}
  refit=(--refit-epochs "${picked[$((n - 3))]}" --shrink "${picked[$((n - 1))]}")
  echo "chosen among $*: ${picked[*]}"
}

# without OPTION...: the words of `settings` without those options and their values, in the array `kept`.
without() {
  kept=()
  local skip=0 word drop dropping
  for word in "${settings[@]}"; do
    if [ $skip = 1 ]; then skip=0; continue; fi
    dropping=0
    for drop in "$@"; do [ "$word" = "$drop" ] && dropping=1; done
    if [ $dropping = 1 ]; then skip=1; continue; fi
    kept+=("$word")
  done
}

for name in popularity text-knn text-knn-recent bpr-mf; do
  if [ ! -f "$runs/$p-$name/metrics.json" ]; then
    echo "start $p-$name  $(date +%H:%M:%S)"
    uv run python -m coldrec.baselines --dataset "$dataset" --protocol chrono --device "$device" --refit --only "$name" "${text[@]}" \
      >> "$runs/logs/$p-baselines.log" 2>&1
  fi
done
for seed in "${seeds[@]}"; do
  run "select/$p-id-s$seed" --tower id --seed "$seed" --batch-size 512 --select ndcg@10_macro
  settle
  epochs=$(uv run python -c "import json; print(json.load(open('$runs/select/$p-id-s$seed/metrics.json'))['best_epoch'])")
  run "$p-id-s$seed" --tower id --seed "$seed" --batch-size 512 --refit-epochs "$epochs"
done
combined "$p-id-pop" --popularity

# The fusion model: selection runs for every candidate text query, each with every shrink factor.
candidates=()
for i in "${!query_names[@]}"; do
  for seed in "${seeds[@]}"; do
    run "select/$p-fusion-${query_names[$i]}-s$seed" --seed "$seed" "${factors[@]}" "${fusion[@]}" "${first_regime[@]}" \
      ${query_options[$i]}
  done
  candidates+=("select/$p-fusion-${query_names[$i]}=${query_options[$i]}")
done
chosen "${candidates[@]}" || exit 1
query=("${picked[@]:0:$((${#picked[@]} - 4))}")  # the text query: everything before --epochs N --shrink F
for i in "${!query_names[@]}"; do
  if [ "${query_options[$i]}" = "${query[*]}" ]; then query_name=${query_names[$i]}; fi
done

# Then its training, with that query: the query's own selection runs are the plain candidate.
candidates=("select/$p-fusion-$query_name=${query[*]}")
for i in "${!train_names[@]}"; do
  for seed in "${seeds[@]}"; do
    run "select/$p-fusion-$query_name-${train_names[$i]}-s$seed" --seed "$seed" "${factors[@]}" "${fusion[@]}" \
      "${first_regime[@]}" "${query[@]}" ${train_options[$i]}
  done
  candidates+=("select/$p-fusion-$query_name-${train_names[$i]}=${query[*]} ${train_options[$i]}")
done
chosen "${candidates[@]}" || exit 1
settings=("${picked[@]:0:$((${#picked[@]} - 4))}")  # query and training
fusion_name=$query_name
for i in "${!train_names[@]}"; do
  if [ "${query[*]} ${train_options[$i]}" = "${settings[*]}" ]; then fusion_name=$query_name-${train_names[$i]}; fi
done

# Last its training regime, with that query and training. Each regime is retrained with its own
# number of epochs and factor.
for seed in "${seeds[@]}"; do
  run "select/$p-fusion-random-s$seed" --seed "$seed" "${factors[@]}" "${fusion[@]}" ${regime_options[1]} "${settings[@]}"
done
for seed in "${es_seeds[@]}"; do
  run "select/$p-fusion-earlystop-s$seed" --seed "$seed" "${factors[@]}" "${fusion[@]}" ${regime_options[2]} "${settings[@]}"
done
regime_selection=("select/$p-fusion-$fusion_name" "select/$p-fusion-random" "select/$p-fusion-earlystop")
regime_seeds=("${seeds[*]}" "${seeds[*]}" "${es_seeds[*]}")
for i in "${!regime_names[@]}"; do
  chosen "${regime_selection[$i]}" || exit 1
  for seed in "${seeds[@]}"; do
    run "$p-${regime_names[$i]}-s$seed" --seed "$seed" "${fusion[@]}" ${regime_options[$i]} "${settings[@]}" "${refit[@]}"
  done
done
candidates=()
for i in "${!regime_names[@]}"; do candidates+=("${regime_selection[$i]}=${regime_options[$i]}"); done
chosen "${candidates[@]}" || exit 1
regime=("${picked[@]:0:$((${#picked[@]} - 4))}")
for i in "${!regime_names[@]}"; do
  if [ "${regime_options[$i]}" = "${regime[*]}" ]; then r=$i; fi
done
chosen_fusion=${regime_names[$r]}
echo "$chosen_fusion" > "$runs/$p-regime"
echo "${regime_selection[$r]}" > "$runs/$p-regime-selection"  # for scripts/choose_encoder.sh

# The ID-only SASRec and the chosen fusion model combined, then the ablations of that fusion model.
gate=$p-gate${chosen_fusion#fusion}
for plain in "" --plain; do
  combined "$gate${plain:+-plain}" --fusion "$chosen_fusion" --select-fusion "${regime_selection[$r]}" \
    --shrink "${refit[3]}" --select-seeds ${regime_seeds[$r]} $plain
done
base=$p-$chosen_fusion
without --replay-lag; no_lag=("${kept[@]}")
without --text-decay --text-nearest; no_text=("${kept[@]}")
for seed in "${ablation_seeds[@]}"; do
  rescore "$base-noshrink-s$seed" "$base-s$seed"
  run "$base-noid-s$seed"     --seed "$seed" "${fusion[@]}" "${regime[@]}" --min-count 1000000 "${settings[@]}" "${refit[@]}"
  run "$base-noenc-s$seed"    --seed "$seed" "${fusion[@]}" "${regime[@]}" --no-encoder "${settings[@]}" "${refit[@]}"
  run "$base-noskip-s$seed"   --seed "$seed" "${model[@]}" --replay-days 70 "${regime[@]}" "${no_text[@]}" "${refit[@]:0:2}"
  run "$base-noreplay-s$seed" --seed "$seed" "${model[@]}" --text-skip "${regime[@]}" "${no_lag[@]}" "${refit[@]}"
done
settle
echo "all done ($dataset)  $(date +%H:%M:%S)"
