# DLRS
Deep Learning in Recommender Systems (PyTorch)

## CS230 project: cold-start sequential recommendation

Code for the course project "Learning When to Trust Item IDs in Cold-Start Sequential
Recommendation". The task is next-item recommendation when part of the
catalog is new: on a time-based split of Amazon Beauty, the 2.7% of products that first appear after
the training cutoff receive 27% of the test interactions.

The fusion model is a SASRec in which

- an item vector is the sum of an adapter over a frozen sentence embedding of the item's title,
  brand, category and description, a learned vector for the item's count range, and the item's ID
  embedding (a shared vector for items without a usable ID);
- the scores also include a text similarity that follows what the user looked at last: the cosine
  between an item's text and the mean text vector of the history, in which an item counts less the
  older it is, averaged with the item's largest similarity to one of the last five history items;
- when ranking, the rest of the score, the trained part, is multiplied by a shrink factor chosen
  on validation;
- training uses history replay: the training period is cut into 70-day windows, and a batch from a
  window is trained against the catalog as it stood when that window started.

Two choices depend on how the samples and the targets are distributed, so they are made on
validation for each dataset. One is how the weights are trained: one pass over the training
examples in time order, one pass in a random order, or a random order for as long as validation
keeps improving (early stopping). Validation picks early stopping on all three datasets: 6 epochs
on Beauty and Toys & Games (with the chosen encoder) and 65 on MovieLens-1M. The other is the
sentence encoder of the item texts, among all-MiniLM-L6-v2 (the default), e5-base-v2, gte-base and
all-MiniLM-L6-v2 fine-tuned on the dataset's training period (`coldrec.finetune`, below), the whole
recipe running once per encoder (`scripts/choose_encoder.sh`): the fine-tuned MiniLM on both Beauty
and Toys & Games (before it existed, gte-base on Beauty and e5-base on Toys & Games). MovieLens-1M
keeps MiniLM: there the text similarity makes no difference, and the other encoders were not tried.
Encoders spread similarities very differently (two random Beauty products have a
cosine of 0.25 with MiniLM and 0.80 with e5), and the text similarity enters the scores with a
learned weight that hardly moves in training. With another encoder that weight therefore starts
where it gives the text the pull the default weight gives MiniLM's: 10 times the ratio of their
similarity spreads over the training items, about 40 to 47. Without that, e5 made fusion worse
(0.0200 against 0.0275 on Beauty validation, with a plain query).

The recommender combines fusion with a plain ID-only SASRec (`coldrec.combine`). An item's score
mixes the two models' probabilities, alpha(n) p_ID + (1 - alpha(n)) p_fusion, where the weight on
the ID model can grow with the item's count n: alpha(n) = sigmoid(a log(1 + n) + b). The ID model
gives no probability to an item it has never seen, so a new item is scored by fusion alone. The
pair (a, b) is chosen on validation, and one weight for every item (a = 0) is kept unless the count
does better by more than one standard error. All three datasets keep one weight: 0.05 on the ID
model on Beauty and Toys & Games, 0.27 on MovieLens-1M.

Replay keeps what a prediction is given older than the interaction it predicts: for a target in a
window, an item's count, whether it has a usable ID, and whether it is new all come from before the
window. Items first seen inside the window are new (count 0, no ID), and items first seen after it
are not candidates. One consequence is that the ID of an item first seen in the last window is
never trained, so at evaluation such an item keeps its count and text but gets no ID. One pass in
time order would do the same for the weights, every step predicting interactions later than all
the ones the weights were fitted on; with early stopping the weights have seen later interactions
of the training period when an example comes up again. Nothing from the test period is used before
it is predicted.

The order matters most when the model is not retrained for a while. In a random order, the ID
table and the text adapter have already been fitted on later interactions of the same items when a
batch comes up, and the model learns to rely on knowledge it will not have at test time. After 30
epochs in a random order on Beauty, users left out of training score 0.056 NDCG@10 inside the
training period and 0.022 in the two months after it (`--holdout`; `runs/figures/beauty-curves-*.png`).

As a system in production would be, every model is retrained on training + validation before it
predicts the test period, which then starts right after its training data. Its settings are chosen
first, on selection runs that train on the training period alone and are scored on the validation
period right after it; `coldrec.choose` reads them and prefers the plainer setting when validation
cannot tell two apart. For the fusion model it chose, on both Amazon datasets and with every
encoder, a text query in which an older item counts half as much as the one after it. With the
fine-tuned encoder it also chose the closest recent item on both, size 128 on Beauty and dropout 0.2
on Toys & Games (with frozen MiniLM: the closest recent item on Beauty, a replay lag of 70 days on
Toys & Games). On MovieLens-1M it chose a query that forgets more slowly (0.85), dropout 0.2 and
size 128. With early stopping the shrink factor is 0.25 on Beauty, 0.5 on Toys & Games and 2 on
MovieLens-1M (0.5 on both Amazon datasets with frozen MiniLM). On MovieLens-1M, where an early-stopping run takes seven hours,
the model is ablated on the first seed only; its number of epochs is chosen on all three (on the first
alone it was 87; those runs are in `runs/aside/ml-1m-earlystop-one-seed/`). On the test period, 18% of
Beauty's targets and 13% of Toys & Games' are items first seen after the training data.
MovieLens-1M is the dense control: there new items are 0.1% of the test targets, and 98% are movies
with more than 20 training ratings.

Test NDCG@10 over all targets, mean and standard deviation over three seeds, with the encoder and
the regime chosen on validation for each dataset (`scripts/run_recipe.sh`; the runs of Beauty and
Toys & Games are in `runs/encoders/minilm-ft/`, of MovieLens-1M in `runs/`, each with the figures by
cold, tail and head targets in its `figures/`). The mixes and the
ablations use the fusion model of the chosen regime, early stopping; on MovieLens-1M the ablations
are of seed 0 only, whose fusion scores 0.1009. The model in bold is what the recipe delivers.

| Model | Beauty | Toys & Games | MovieLens-1M |
| --- | --- | --- | --- |
| Popularity | 0.0047 | 0.0048 | 0.0207 |
| BPR-MF | 0.0212 | 0.0120 | 0.0215 |
| Text nearest-neighbour | 0.0184 | 0.0195 | 0.0058 |
| Text nearest-neighbour, recent items | 0.0258 | 0.0299 | 0.0153 |
| SASRec, ID only | 0.0382 ± 0.0005 | 0.0131 ± 0.0006 | 0.0841 ± 0.0011 |
| SASRec, ID only + popularity | 0.0382 ± 0.0005 | 0.0130 ± 0.0004 | 0.0942 ± 0.0008 |
| Fusion, one pass in time order | 0.0314 ± 0.0004 | 0.0354 ± 0.0006 | 0.0639 ± 0.0001 |
| Fusion, random order, one epoch | 0.0302 ± 0.0003 | 0.0342 ± 0.0001 | 0.0717 ± 0.0007 |
| Fusion, random order, early stop (chosen) | 0.0311 ± 0.0007 | 0.0353 ± 0.0006 | 0.1014 ± 0.0005 |
| **ID only + fusion, weight by count** | **0.0438 ± 0.0004** | **0.0352 ± 0.0005** | **0.1017 ± 0.0007** |
| ID only + fusion, one weight | 0.0438 ± 0.0004 | 0.0352 ± 0.0005 | 0.1017 ± 0.0007 |
| ID only + fusion, learned gate | 0.0438 ± 0.0004 | 0.0300 ± 0.0006 | 0.1017 ± 0.0007 |
| ID only + fusion, learned gate with confidence | 0.0438 ± 0.0004 | 0.0352 ± 0.0005 | 0.0988 ± 0.0006 |
| Fusion, no shrink factor | 0.0217 ± 0.0007 | 0.0324 ± 0.0002 | 0.1000 |
| Fusion, no IDs | 0.0302 ± 0.0002 | 0.0346 ± 0.0004 | 0.1011 |
| Fusion, no Transformer | 0.0301 ± 0.0002 | 0.0321 ± 0.0002 | 0.0216 |
| Fusion, no text similarity | 0.0157 ± 0.0002 | 0.0191 ± 0.0005 | 0.1015 |
| Fusion, no replay | 0.0351 ± 0.0004 | 0.0323 ± 0.0002 | 0.1040 |

The encoders compared, each with the fusion model of the regime its own recipe chose (early
stopping in every case): validation NDCG@10 of that fusion model, mean and standard error over the
seeds, and test NDCG@10 of the fusion model, overall and on new items, and of its mix with the
ID-only SASRec (weight by count).

| Encoder | Beauty: validation | test, fusion | new items | test, mix | Toys & Games: validation | test, fusion | new items | test, mix |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all-MiniLM-L6-v2 | 0.0358 ± 0.0001 | 0.0283 | 0.0306 | 0.0443 | 0.0256 ± 0.0002 | 0.0336 | 0.0920 | 0.0340 |
| e5-base-v2 | 0.0372 ± 0.0002 | 0.0292 | 0.0324 | 0.0456 | 0.0262 ± 0.0001 | 0.0347 | 0.0969 | 0.0350 |
| gte-base | 0.0380 ± 0.0002 | 0.0281 | 0.0329 | 0.0446 | 0.0257 ± 0.0001 | 0.0334 | 0.0974 | 0.0333 |
| all-MiniLM-L6-v2, fine-tuned | **0.0413 ± 0.0001** | 0.0311 | 0.0301 | 0.0438 | **0.0281 ± 0.0001** | 0.0353 | 0.0700 | 0.0352 |

Alone, the ID-only SASRec is the better model on Beauty and fusion on Toys & Games; mixing the two
gives the recipe's model on all three datasets. On Beauty the mix adds 0.0056 to the ID-only SASRec
(paired bootstrap over users, seed 0: +0.0049, 95% interval [+0.0025, +0.0074]). On Toys & Games it
ties fusion (-0.0001, within noise on each seed; with the frozen e5 it added 0.0003), and on
MovieLens-1M 0.0003 (+0.0000 to +0.0005 on the three seeds, significant on one): a fitted fusion
model has IDs of its own, and a separate ID model has little left to add. The weight need not
depend on the count: all three datasets keep one weight (0.05 on the ID model on Beauty and Toys &
Games, 0.27 on MovieLens-1M; on MovieLens-1M, chosen on the first seed alone, a slope that gave the
ID model more weight on rarely rated movies; on three seeds it is within a standard error of one
weight). With the frozen e5, Toys & Games chose a slope, which added 0.0001 on test.

A gate learned per user and item (`coldrec.gate`) does no better. It starts as the count gate and is
fitted to the validation predictions of the selection runs, with features of the item (count, age,
count over the last 70 days) and of the user (history length, share of new items taken, days since
the last item, and optionally how unsure each model is), and 30% of the validation users, held out,
decide how many passes to keep. On Beauty no pass improves the held-out users, with or without the
models' uncertainty, so the gate stays the count gate. Wherever it moves, it loses on test: on Toys
& Games without the uncertainty (held-out gain below 0.0001 after two passes; test 0.0300 against
0.0352, as it gives the weak ID model more weight on known items), on MovieLens-1M with it (held-out
0.1483 against 0.1478; test 0.0988 against 0.1017, -0.0028 to -0.0032 on the three seeds, each
significant), and on Beauty with the frozen gte-base (held-out 0.0459 against 0.0449; test 0.0427
against 0.0446): the retrained models are more confident than the selection runs the gate was
fitted to. A first version fitted from scratch did
worse still (Beauty 0.0408, Toys & Games 0.0288; `runs/explore/gate-learned-v1/`). Where each model
wins shows in each folder's `figures/<dataset>-chrono-count-ranges-test.png`: on Beauty fusion leads
on new items, the mix on items seen 1 to 50 times, and the ID-only SASRec on items seen more than
50 times (with gte-base the mix led from 6 to 50 and the ID model above 100).

A stronger encoder is a small lever. On validation the stronger encoders improve the text ranker by
about 5% and the fusion model by 6% on Beauty and 2% on Toys & Games; on test the mix gains 0.0003
on Beauty and 0.0010 on Toys & Games, neither significant (seed 0: -0.0001 [-0.0011, +0.0009] and
+0.0009 [-0.0007, +0.0024]). On Beauty validation preferred gte, while e5 did better on test.

A fine-tuned encoder helps known items, not new ones. `coldrec.finetune` fine-tunes all-MiniLM-L6-v2
on pairs of items one user took one after the other, all before the validation period (138k pairs
on Beauty, 116k on Toys & Games), with an in-batch contrastive loss both ways (scale 20, batches of
64 pairs, one epoch, AdamW at 2e-5; about seven hours per dataset on a 32-core CPU spot instance,
as the base-size encoders were too slow without a GPU). The text gets better: the next item of a
validation-period pair ranks in the text top 10 among all items for 10.5% of pairs instead of 8.7%
on Beauty (top 100: 22.9% against 19.1%) and 12.3% against 11.1% on Toys & Games (26.1% against
23.3%), also when the next item is new (16.9% against 12.0%; 16.5% against 12.7%), and the text
nearest-neighbour baselines improve on test in every bucket. Validation picks it on both datasets,
and fusion gains on test (Beauty +0.0035 [+0.0017, +0.0054] over gte-base, seed 0; Toys & Games
+0.0008, within noise), but all of it on known items: on Toys & Games fusion loses 28% of its
accuracy on new items (0.0700 against 0.0969 with e5; -0.0267 [-0.0361, -0.0175]), and neither mix
changes significantly (Beauty -0.0010 [-0.0025, +0.0006], Toys & Games +0.0001 [-0.0021, +0.0022]).
The loss comes with the IDs: fusion without IDs on the fine-tuned encoder keeps most of the new-item
accuracy (0.0914; with e5, removing IDs changed it only from 0.0969 to 0.1009), so known items, with
a sharper text vector and an ID, now outrank new ones. Validation barely sees it (new items on Toys
& Games validation: 0.0914 against 0.0996 with frozen MiniLM), as it has few new items.

Choosing on validation does not always pay on test. On Beauty, early stopping and the fine-tuned
encoder both won on validation, and the mix with them scores 0.0438 against 0.0458 for the recipe
before either choice, MiniLM in one pass (with gte-base it was 0.0446; -0.0015 [-0.0027, -0.0003]
on seed 0). Both choices are made on fusion's own validation score; on the validation score of the
mix, Beauty would have kept one pass with frozen MiniLM at least (0.0410 against 0.0406, within one
standard error); the fine-tuned encoder leads there too (0.0448). On Toys & Games the choices gain a
little (0.0352 against 0.0346 before).

A weight that grows with the count also favours popular items. The baseline that does only that is
the ID-only SASRec with a popularity term, log p_ID + beta log(1 + n) with beta chosen on validation
(`coldrec.combine --popularity`). It adds nothing on the Amazon datasets: validation picks beta = 0
on Beauty, and on Toys & Games the beta it picks (0.5) does not carry over to test (-0.0005, p = 0.2).
On MovieLens-1M it beats the mix with the one-pass fusion (0.0942 against 0.0890, +0.0057
[+0.0048, +0.0066]): that mix's count gate was mostly a popularity correction, worse than the
ID-only SASRec on every movie with fewer than 200 ratings. The early-stopping fusion, with a
learned vector per count range, does better than the popularity term by itself (the mix with it:
+0.0064 [+0.0045, +0.0083] on seed 0).

Replay is what keeps the inputs of every training example from looking ahead, and what makes fusion
recommend new items, but with early stopping it costs Beauty accuracy overall: without it fusion
scores 0.0351 against 0.0311, 0.015 more on frequent items and 0.005 less on new ones (with gte-base
0.0325 against 0.0281, with frozen MiniLM 0.0341 against 0.0283). On Toys & Games it helps (0.0323
without it against 0.0353, and half the new-item accuracy: 0.035 against 0.070). On MovieLens-1M it costs
a little (0.1040 without it, +0.0031 [+0.0020, +0.0041]; in one pass 0.0805 against 0.0639): replay
treats a movie as new until it has been rated in an earlier window, but the movies are old and the
log just starts in April 2000.

The other ablations of the early-stopping fusion on MovieLens-1M (seed 0): without the Transformer
it collapses (0.0216), without the shrink factor it loses a little (0.1000, -0.0009 [-0.0013,
-0.0004]), and without the text similarity (0.1015) or without IDs (0.1011, +0.0002 [-0.0012,
+0.0015]) it is unchanged. Fitted to a dense log, the model has no use for IDs on top of the text and
count vectors; presumably the text adapter alone tells the movies apart, as their titles are
distinct. On the Amazon datasets IDs help a little overall (Beauty 0.0302 without them against
0.0311, Toys & Games 0.0346 against 0.0353) but cost new items (0.0354 against 0.0301 on Beauty,
0.0914 against 0.0700 on Toys & Games). The other Amazon ablations: without the text similarity
fusion loses half its accuracy (0.0157, 0.0191), without the shrink factor 30% on Beauty and 8% on
Toys & Games, without the Transformer 3% and 9%.

On Beauty the mix gives up half of what fusion does for new items (0.030 down to 0.015; with
gte-base 0.033 down to 0.010; with the one-pass MiniLM fusion 0.051 down to 0.016): a new item gets only fusion's share of the probability, while
an item the ID model knows gets both shares. Validation does not ask for more weight on new items
(a bonus added to their scores lowers validation NDCG@10), and the reason is the periods themselves.
Items first seen in the period take 8% of the validation targets and 18% of the test ones (Toys &
Games: 5% and 13%), and over the 70-day windows of the year and a half before, that share moved
between 5% and 17% with no trend, so nothing before the test period showed it would be rich in new
items (`runs/figures/new-items-over-time.png`).

Training in time order matters little once the model is retrained, but one pass leaves a model of
a dense log far from fitted (MovieLens-1M: 0.0639 against 0.1014 with early stopping). For a model
left months out of date, the order matters a lot (the runs of that protocol are in
`runs/explore/recipe-oct13/` and `frozen-oct18/`).

The form in the proposal, a learned gate mixing the ID and text embeddings with random ID dropout,
is still available (`--tower gate`); it did not recommend new items at all. Rerun under the current
protocol on Beauty (the chosen fusion settings with this item vector and no text similarity, three
seeds, `runs/encoders/minilm-ft/beauty-chrono-proposal-gate-s*`): 0.0163 on test, 0 on new items,
with a gate that puts 0.55 of the weight on the ID for new items and 0.68 above 100 interactions;
fusion's own item vector without the text similarity does no better (0.0157, also 0 on new items). Its runs are in
`runs/explore/`, with those of an intermediate version that looked ahead during training
(`lookahead/`), of a recipe that trained in a random order with early stopping (`random-order/`),
of the comparisons that led to the time order (`order/`, `reg/`), of the first time-order recipe,
whose text query was the plain mean of the history (`mean-query/`), and of early stopping chosen on
one seed on the Amazon datasets (`earlystop-seed0/`). Selection runs of the current recipe are in
`runs/select/` and, for the other encoders, in `runs/encoders/*/select/`; the runs of the recipe with
frozen MiniLM on the Amazon datasets stay in `runs/`, and those with gte-base and e5-base in
`runs/encoders/`, for the comparison of encoders.

### Setup

```bash
uv sync                                              # Python 3.12 environment in .venv
uv run python -m coldrec.prepare --dataset beauty    # download (~145 MB), parse, embed item text
uv run python -m coldrec.prepare --dataset toys      # the same for Toys & Games (~185 MB)
uv run python -m coldrec.prepare --dataset ml-1m     # the same for MovieLens-1M (~6 MB)
uv run pytest
```

### Running experiments

```bash
scripts/run_recipe.sh beauty 0 1 2                        # baselines and the recipe, three seeds
ABLATION_SEEDS=0 scripts/run_recipe.sh ml-1m 0 1 2       # ablated on seed 0 only
TEXT_ENCODER=thenlper/gte-base COLDREC_RUNS=runs/encoders/gte-base ABLATION_SEEDS= scripts/run_recipe.sh beauty 0 1 2   # with another encoder
uv run python -m coldrec.finetune beauty --device cpu      # MiniLM fine-tuned on co-interactions -> models/beauty-all-MiniLM-L6-v2-ft
TEXT_ENCODER=models/beauty-all-MiniLM-L6-v2-ft COLDREC_RUNS=runs/encoders/minilm-ft ABLATION_SEEDS= scripts/run_recipe.sh beauty 0 1 2
scripts/choose_encoder.sh beauty e5-base gte-base minilm-ft   # the encoder on validation; then ablate it (ABLATION_SEEDS unset)
JOBS=4 ABLATION_SEEDS=0 scripts/three_seed_earlystop.sh ml-1m   # early stopping chosen on three seeds (16 cores)
COLDREC_RUNS=runs/encoders/minilm-ft uv run python -m coldrec.plots --dataset beauty   # figures of a runs folder
uv run python -m coldrec.plots --new-items                # share of interactions on new items over time
COLDREC_RUNS=runs/encoders/minilm-ft uv run python -m coldrec.gate beauty --fusion fusion-earlystop \
  --select-fusion select/beauty-chrono-fusion-earlystop --shrink 0.25 --without-confidence   # the learned gate
COLDREC_RUNS=runs/encoders/minilm-ft uv run python -m coldrec.qualitative beauty --fusion fusion-earlystop   # examples
uv run python -m coldrec.report --prefix beauty-chrono    # table, averaged over seeds
uv run python -m coldrec.report --prefix select/beauty-chrono --part val   # the runs the settings were chosen on
uv run python -m coldrec.plots --dataset beauty           # figures and their numbers, in runs/figures/
uv run python -m coldrec.compare beauty-chrono-gate-s0 beauty-chrono-id-s0   # paired bootstrap
uv run python -m coldrec.combine beauty --select-fusion select/beauty-chrono-fusion-decay0.5-near5 --shrink 0.5   # the combination alone
uv run python -m coldrec.combine beauty --popularity      # the ID model with a popularity term
uv run python -m coldrec.plots --dataset beauty --curves-run explore/reg/beauty-diag-fusion-s0   # curves of a --holdout run
```

A one-pass run takes about a minute on a laptop CPU and an early-stopping run 5 to 10 minutes on
the Amazon datasets; the whole recipe takes about three hours per Amazon dataset and two days on
MovieLens-1M, where an early-stopping run takes seven hours. `scripts/run_recipe.sh` lists the exact options of each model; single runs go through
`uv run python -m coldrec.train`, whose main options are:

| Option | Effect |
| --- | --- |
| `--dataset` | `beauty`, `toys` (both Amazon), or `ml-1m` |
| `--protocol` | `chrono`: train on the earliest 80% of interactions, validate on the next 10%, test on the last 10%; each target is predicted only from the user's interactions on strictly earlier days. `loo`: standard leave-one-out, used to check the implementation against published SASRec numbers |
| `--tower` | `id` (plain SASRec), `text`, `sum` (text + count + ID, the current model), `gate` and `threshold` (the forms first tried) |
| `--objective` | `next-item`: every position predicts the following item. `next-day` (chrono only): the last position predicts the user's next day of items, which is what the evaluation asks |
| `--id-dropout P` | hide each item's ID with probability P in a training step (its count is kept) |
| `--replay-days D` | history replay with D-day windows (next-day only). `--replay` below 1 trains only that share of the batches this way and the rest against the end-of-training catalog, which looks ahead |
| `--replay-lag DAYS` | train each replay window against the catalog as it stood DAYS before the window started, so that items look as out of date as they will at test time |
| `--time-order` | go through the training examples oldest first instead of in a random order (next-day only); with `--epochs 1` every step predicts interactions that are later than everything the weights were fitted on |
| `--text-skip` | add the text nearest-neighbour similarity to the scores, with a learned scale (next-day only) |
| `--text-decay R`, `--text-nearest K` | the query of that similarity: weight a history item by R to the power of its age instead of taking the plain mean, and average the result with each item's largest similarity to one of the K most recent history items |
| `--text-encoder NAME` | sentence encoder of the item texts (embeddings cached per encoder); `--text-scale S` sets the starting weight of the text similarity (10), and `--text-scale-matched` starts it where another encoder's text gets the same pull as MiniLM's with that weight |
| `--text-center` | centre the text vectors on the items seen in training (tried; puts encoders on one scale but hurts MiniLM) |
| `--text-attention` | let the Transformer weigh the history items in that query, starting from the `--text-decay` weights (tried; worse on validation) |
| `--min-count K` | ignore the ID of items with fewer than K training interactions |
| `--no-encoder`, `--text-query` | ablations of the sequence model: replace the Transformer by one vector shared by all users, or let its state also move the query of the text similarity |
| `--dropout P`, `--weight-decay W`, `--id-weight-decay W`, `--dim D` | regularization: dropout in the Transformer, decoupled weight decay on the weight matrices and embedding tables, a separate rate for the ID embeddings, and the embedding size |
| `--shrink F ...` | multiply the trained part of the scores (everything but the text similarity) by a factor when ranking; with several factors, the best pair of epoch and factor on validation is kept |
| `--holdout S` | leave a share S of the users out of training and report, every epoch, the loss and NDCG@10 on their training-period examples next to those of users that are trained on: the gap is overfitting to users, and what validation loses beyond it is the passing of time |
| `--refit-epochs N` | train on the training and validation periods together for exactly N epochs, the number selected on validation, and evaluate on test |
| `--gap` | for choosing settings: stop the training data one validation period before the validation period, so that validation lies as far behind training, with as many unseen items, as the test period does in the normal split; the test set is not evaluated |
| `--text-mix` | with `--text-skip`: mix the distribution given by the text similarity with the one given by the trained scores, with a learned gate per user, instead of adding the two scores |
| `--init-from RUN` | start from the weights of a finished run |
| `--train-only NAME ...` | train only parameters whose name contains one of the strings, e.g. `tower.mask_emb` |
| `--ema D` | evaluate and keep an exponential moving average of the weights |
| `--select ndcg@10_macro` | stop on the mean of the cold, tail and head NDCG@10 instead of NDCG@10 over all targets; `--select last` keeps the last epoch |
| `--rescore RUN` | instead of training, rank with the model of a finished run and the first `--shrink` factor (the recipe's ablation of the factor) |
| `--check-done` | instead of training, exit with 1 if the finished run `--run-name` was made with other options; the recipe reports such runs as stale |

Each run writes `metrics.json` (with the validation metrics of every epoch), the per-target ranks and
the model weights to `runs/<name>/`.

### Layout

| File | Contents |
| --- | --- |
| `coldrec/data.py` | download, parsing, the two splits, padding |
| `coldrec/text.py` | frozen sentence-encoder embeddings of item text, cached |
| `coldrec/finetune.py` | fine-tunes the sentence encoder on items one user took one after the other in the training period (in-batch contrastive loss), saved under `models/` |
| `coldrec/model.py` | item towers and the SASRec encoder |
| `coldrec/evaluate.py` | full-catalog NDCG@10 and Recall@10, overall and by training-count bucket |
| `coldrec/train.py` | training loop and CLI |
| `coldrec/baselines.py` | popularity, text nearest-neighbour and BPR-MF baselines |
| `coldrec/choose.py` | picks the settings, the number of epochs and the shrink factor from the selection runs |
| `coldrec/combine.py` | combines the ID-only SASRec with fusion, with a weight that depends on the item's count, or with item popularity |
| `coldrec/gate.py` | a learned gate between the two, per user and item, fitted on the validation predictions of the selection runs |
| `coldrec/qualitative.py` | examples of recommendations by product title, for the three models |
| `coldrec/report.py` | table of finished runs, averaged over seeds |
| `coldrec/compare.py` | paired bootstrap between two runs |
| `coldrec/plots.py` | report figures: NDCG by bucket, rank curves, learning curves |
| `scripts/run_recipe.sh` | every run of the current recipe for one dataset |
| `scripts/choose_encoder.sh` | chooses the text encoder on validation among the recipe's runs with each encoder |
| `scripts/three_seed_earlystop.sh` | early stopping chosen on three seeds where it was chosen on one, and everything that depends on it redone |
