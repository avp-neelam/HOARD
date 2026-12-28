"""HOARD: Hold Off And Route Downstream.

data.py             dataset lists, featurization, few-label splits, corpus IO
generators.py       label-free random graphs (the five structure families)
teachers.py         label generators F / N / C, held-out tree and mixed teachers, difficulty matching
models.py           GraphSAGE / GCN encoder, and MixEncoder (the gate over the experts)
objectives.py       pretraining objectives
real_data.py        loaders for the real datasets
graphpfn_bridge.py  mixes our teachers into GraphPFN's pretraining (A5)
"""
