#!/bin/bash
# Choose the text encoder of the fusion model on validation, after scripts/run_recipe.sh has run once
# with the default encoder (runs/) and once per other encoder in its own folder, e.g.
#
#   TEXT_ENCODER=intfloat/e5-base-v2 COLDREC_RUNS=runs/encoders/e5-base ABLATION_SEEDS= scripts/run_recipe.sh beauty 0 1 2
#   scripts/choose_encoder.sh beauty e5-base gte-base
#
# Each encoder takes part with the fusion model of the regime its own recipe chose (recorded in
# <folder>/<dataset>-chrono-regime-selection); the default encoder (MiniLM) comes first and is kept
# unless another one does better by more than one standard error (coldrec.choose). Prints the chosen
# folder. Its ablations then still need a run of the recipe with ABLATION_SEEDS unset.
cd "$(dirname "$0")/.." || exit 1
unset COLDREC_RUNS  # the names below are relative to runs/
dataset="$1"; shift
p="$dataset-chrono"
candidates=("$(cat "runs/$p-regime-selection")=runs")
for name in "$@"; do
  candidates+=("encoders/$name/$(cat "runs/encoders/$name/$p-regime-selection")=runs/encoders/$name")
done
uv run python -m coldrec.choose "${candidates[@]}" 2>&1 | grep -E "<- best|^chosen"
