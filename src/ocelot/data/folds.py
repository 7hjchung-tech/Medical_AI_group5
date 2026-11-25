"""K-fold split of the OCELOT train split (organ-stratified), for out-of-fold tissue predictions.

The cell model's tissue context (A-2 ctx FiLM) must look the same in training and at validation time. A tissue model
predicting its own training images is near-perfect there, so train-time context comes from fold models that did
not see the image (out-of-fold); val context comes from the tissue model trained on all of train.
"""
import json

import numpy as np


def train_folds(root, k=5, seed=0):
    """-> list of k sorted id lists (held-out ids per fold), stratified by organ. Train split only."""
    pairs = json.loads((root / "metadata.json").read_text())["sample_pairs"]
    ids = sorted(p.stem for p in (root / "images/train/cell").glob("*.jpg"))
    rng = np.random.default_rng(seed)
    folds = [[] for _ in range(k)]
    by_organ = {}
    for i in ids:
        by_organ.setdefault(pairs[i]["organ"], []).append(i)
    start = 0
    for organ in sorted(by_organ):
        members = list(rng.permutation(by_organ[organ]))
        for j, i in enumerate(members):
            folds[(start + j) % k].append(i)
        start += len(members)  # continue round-robin so fold sizes stay balanced
    return [sorted(f) for f in folds]


def fold_train_ids(root, k, i, seed=0):
    """Train ids of fold model i (everything except held-out fold i)."""
    held = set(train_folds(root, k, seed)[i])
    return sorted(set(sum(train_folds(root, k, seed), [])) - held)
