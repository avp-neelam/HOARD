#!/bin/bash
# Data. The other real datasets are downloaded by PyTorch Geometric on first use.
#   bash scripts/01_data.sh corpus     the 5,500 synthetic graphs (CPU; deterministic)
#   bash scripts/01_data.sh theta      labels that move from contrast to neighborhood problems (development graphs)
#   bash scripts/01_data.sh newlabels  four more kinds of labels: structure, propagated (agree, differ), mixture
#   bash scripts/01_data.sh releases   lastfm-asia and facebook from their authors' releases
#   bash scripts/01_data.sh fresh      github, squirrel, chameleon and artnet-exp from their authors' releases, then a check of all eight new datasets
#   bash scripts/01_data.sh relabel    200 subgraphs of the test datasets with teacher and difficulty-matched labels (A4)
source "$(dirname "$0")/common.sh"
J=${JOBS:--1}; export OMP_NUM_THREADS=1
case "$1" in
  corpus) python experiments/build_corpus.py --out data/corpus_v1 --jobs "$J" ;;
  theta) python experiments/extend_corpus.py --variant theta --splits dev --out data/corpus_v4 --jobs "$J" ;;
  newlabels) python experiments/extend_corpus.py --variant real --splits dev:pretrain --out data/corpus_v2 --jobs "$J" ;;
  releases)
    mkdir -p data/snap data/uci
    curl -fL -o data/snap/lastfm_asia.zip https://snap.stanford.edu/data/lastfm_asia.zip
    curl -fL -o data/uci/facebook_large.zip "https://archive.ics.uci.edu/static/public/527/facebook+large+page+page+network.zip"
    python - <<'PY'
import hashlib, sys
sys.path.insert(0, ".")
from hoard.real_data import RELEASES
for name, (path, sha, *_) in RELEASES.items():
    ok = hashlib.sha256(open(path, "rb").read()).hexdigest() == sha
    print(name, "ok" if ok else f"MISMATCH: {path} is not the file used in the paper")
PY
    ;;
  fresh)
    F=data/pyg/fresh_raw; mkdir -p $F
    curl -fL -o $F/git_web_ml.zip https://snap.stanford.edu/data/git_web_ml.zip
    for n in squirrel chameleon; do curl -fL -o $F/${n}_filtered.npz https://github.com/yandex-research/heterophilous-graphs/raw/main/data/${n}_filtered.npz; done
    curl -fL -o $F/artnet-exp.zip "https://zenodo.org/records/16895532/files/artnet-exp.zip?download=1"
    FRESH_EVAL=1 python experiments/check_fresh.py ;;
  relabel)
    export FINAL_EVAL=1
    python experiments/build_semireal.py --datasets $TEST --out data/semireal_test_v1 --per-dataset 25 --jobs "$J"
    python experiments/build_semireal_matched.py --datasets $TEST --out data/semireal_test_v4 --check data/semireal_test_v1 --per-dataset 25 --jobs "$J" ;;
  *) echo "usage: $0 corpus | theta | newlabels | releases | fresh | relabel"; exit 2 ;;
esac
