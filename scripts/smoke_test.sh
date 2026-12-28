#!/bin/bash
# The whole pipeline in miniature, on CPU, in a few minutes: tiny corpus, 40 pretraining steps, one evaluation of picking and the gate.
source "$(dirname "$0")/common.sh"
T=${SMOKE_DIR:-outputs/smoke}; rm -rf "$T"; mkdir -p "$T"
python experiments/build_corpus.py --out $T/corpus --n-pretrain 64 --n-dev 16 --n-eval 16 --shard 64 > $T/corpus.log 2>&1 || { cat $T/corpus.log; exit 1; }
for v in F N C all; do
  python experiments/pretrain_transfer.py --config sup-$v --corpus $T/corpus --out $T/ck/sup-${v}_sage_s0 --steps 40 --graphs-per-step 8 --dev-graphs 8 --device cpu | tail -1; done
python experiments/eval_transfer.py --device cpu --corpus $T/corpus --tasks synth --split eval --keys F0:N0 --n-graphs 2 --seeds 1 --budgets 0.1 --modes ft \
  --ckpts $T/ck/sup-{F,N,C,all}_sage_s0/ckpt_100.pt "mix-val@$T/ck/sup-{m}_sage_s0/ckpt_100.pt" scratch:sage --out $T/eval/shard_0.csv
python - $T/eval <<'PY'
import sys
sys.path.insert(0, "experiments")
from analyze_mixture import load, table
p = table(load([sys.argv[1]]))[0]
print(p[["sup-F", "sup-N", "sup-C", "sup-all", "val-select", "mix-val", "scratch"]].round(1).to_string())
print("smoke test passed (scores are meaningless after 40 steps)")
PY
