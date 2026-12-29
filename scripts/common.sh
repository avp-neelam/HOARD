# Shared by the numbered scripts. Run them from the repository root. Settings (environment variables):
#   SHARDS=8     split an evaluation into 8 processes that run side by side (default 1)
#   SHARD=3      with SHARDS, run only shard 3 (for one job per shard on a cluster)
#   DEVICE=cpu   device for the evaluations (default: cuda if available)
# Evaluations can be stopped and restarted: finished tasks in the output file are skipped.
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONUNBUFFERED=1
CK=checkpoints/transfer
DEV=amazon-ratings:pubmed:questions:wiki-cs:roman-empire
TEST=tolokers:minesweeper:facebook:lastfm-asia:amazon-photo:coauthor-cs:citeseer:actor
FRESH=cora:dblp:amazon-computers:coauthor-physics:github:squirrel:chameleon:artnet-exp

# evaluate <name> <eval_transfer.py arguments>: writes results/transfer_eval/<name>/shard_<i>.csv
evaluate() {
  local name=$1 k=${SHARDS:-1} i pids=(); shift
  for i in ${SHARD:-$(seq 0 $((k - 1)))}; do
    python experiments/eval_transfer.py ${DEVICE:+--device $DEVICE} "$@" --shard "$i/$k" --out "$OUT/$name/shard_$i.csv" & pids+=($!)
  done
  for i in "${pids[@]}"; do wait "$i"; done
}
OUT=${OUT:-rerun/transfer_eval}   # not results/, so a rerun never mixes with the released files
