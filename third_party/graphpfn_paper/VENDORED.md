# Vendored: GraphPFN paper code

Source: https://github.com/yandex-research/graphpfn, directory `paper/`, commit 3b9b115490249cc777227c846babfb55f35bd8c4
(fetched 2026-12-06). Apache 2.0, see LICENSE, NOTICE and LICENSES/ (LimiX, TabICL, TabPFN components).

Copied: lib/, bin/, vendor/, exp/graphpfn/pretrain/. Not modified. Our changes live outside this directory
(hoard/graphpfn_bridge.py, experiments/continue_graphpfn.py) and patch in at runtime.
Run with this directory on PYTHONPATH (the code uses `import lib`, `import bin`).
