"""Mix episodes labeled by our teachers into GraphPFN's pretraining loop (the A5 continuation).

GraphPFN's sampler draws one `PriorDataset` per episode in `lib.graphpfn.prior.sampler._sample_dataset_with_retry`.
`install_mixture(p, mechs)` wraps that function so that with probability p an episode comes from one of the given
teachers instead, built at GraphPFN's sizes and passed through GraphPFN's own feature post-processing and sanity
checks. Requires the vendored paper code on sys.path (`import lib`).

The wrapper must be installed in every DataLoader worker. GraphPFN's loader uses the "spawn" context, which
re-imports the launcher's __main__ module, so call `install_mixture` at the *top level* of the launcher
(experiments/continue_graphpfn.py), reading p from the environment.
"""
from __future__ import annotations

import numpy as np

_STATS = {"teacher": 0, "graphpfn": 0, "teacher_retries": 0}
_MIX_ON = [True]  # switched off by pure_prior() so in-training evaluation sees GraphPFN's prior in every arm


class pure_prior:
    """Context manager: sample only from GraphPFN's own prior (used around in-training synthetic evaluation)."""

    def __enter__(self):
        _MIX_ON[0] = False

    def __exit__(self, *exc):
        _MIX_ON[0] = True


def mechanism_dataset(config: dict, rng: np.random.Generator, mechs: list[str]) -> dict:
    """One episode labeled by one of our teachers (hoard/teachers.py: F N C S L H M ...), on a
    corpus-style graph (er / sbm / hsbm / pa / geo) at GraphPFN's sampled size, difficulty-matched as in the corpus.
    Used by the targeted GraphPFN continuation: the matched / mismatched priors mix these episodes into
    GraphPFN's own prior. Raises SanityCheckError when the teacher misses its target or GraphPFN's checks fail."""
    import torch
    from lib.graphpfn.prior.checks import SanityCheckError, check_dataset
    from lib.graphpfn.prior.postprocessing import compute_n_train_nodes, drop_constant_features, process_features
    from lib.util import TaskType

    from hoard import teachers as T

    prior = config["prior"]
    n = int(prior["graph"]["n_nodes"])
    n_train = compute_n_train_nodes(n, prior["train_ratio"])
    deg = float(np.exp(rng.uniform(np.log(2.0), np.log(15.0))))
    d = int(rng.integers(8, 49))
    kind = str(rng.choice(T.STRUCTURES))
    A = {"er": lambda: T.er_graph(n, deg, rng), "sbm": lambda: T.latent_sbm_graph(n, deg, rng)[0],
         "hsbm": lambda: T.hier_sbm_graph(n, deg, rng)[0], "pa": lambda: T.pa_graph(n, deg, rng),
         "geo": lambda: T.geometric_graph(n, deg, rng)[0]}[kind]()
    X = rng.standard_normal((n, d))
    smooth = rng.uniform(0.0, 0.5)
    X = (1 - smooth) * X + smooth * (T.row_norm(A) @ X)
    X = ((X - X.mean(0)) / (X.std(0) + 1e-6)).astype(np.float32)
    mech = str(rng.choice(mechs))
    y, _ = T.label(A, X, mech, rng, tries=10)
    if y is None:
        raise SanityCheckError(f"teacher {mech} missed its difficulty target")
    C = int(y.max()) + 1

    perm = rng.permutation(n)
    inv = np.empty_like(perm); inv[perm] = np.arange(n)
    Ac = A.tocoo()
    edges = torch.from_numpy(np.stack([inv[Ac.row], inv[Ac.col]]).astype(np.int64))
    feats = torch.from_numpy(X[perm])
    labels = torch.from_numpy(y[perm].astype(np.float32))
    post = prior["postprocessing"]
    feats = process_features(feats, p_cat=post["p_cat"], max_categories=post["max_categories"],
                             do_permute_features=post["permute_features"])
    _, mask = drop_constant_features(feats[:n_train])
    feats = feats[:, mask]
    task_type = TaskType.BINCLASS if C == 2 else TaskType.MULTICLASS
    check_dataset(features=feats, labels=labels, n_train_nodes=n_train, task_type=task_type,
                  min_features=config["sanity_check"]["min_features"], n_classes=None if C == 2 else C)
    return {"features": feats, "labels": labels, "edges": edges, "n_train_nodes": n_train,
            "task_type": task_type, "_subgen": f"mech/{mech}"}


def install_mixture(p: float, mechs: list[str] | None, max_retries: int = 10) -> None:
    """Wrap GraphPFN's per-episode sampler: with probability p, return an episode labeled by one of the
    `mechs` teachers instead."""
    if p <= 0:
        return
    import torch
    from lib.graphpfn.prior import sampler as S
    from lib.graphpfn.prior.checks import SanityCheckError

    if getattr(S._sample_dataset_with_retry, "_hoard", False):
        return
    orig = S._sample_dataset_with_retry

    def mixed(config, max_retries_orig: int = 3):
        # torch RNG is seeded per worker by GraphPFN (delu), so draws are reproducible per run
        if not _MIX_ON[0] or float(torch.rand(())) >= p:
            _STATS["graphpfn"] += 1
            return orig(config, max_retries_orig)
        seed = int(torch.randint(0, 2**62, ()))
        rng = np.random.default_rng(seed)
        for _ in range(max_retries):
            try:
                ds = mechanism_dataset(config, rng, mechs)
                ds.pop("_subgen", None)
                _STATS["teacher"] += 1
                return ds
            except SanityCheckError:
                _STATS["teacher_retries"] += 1
        raise SanityCheckError(f"teacher episode failed {max_retries} sanity checks")

    mixed._hoard = True
    S._sample_dataset_with_retry = mixed
