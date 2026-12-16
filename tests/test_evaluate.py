"""Tests for the grouping math in evaluate.py, using tiny hand-made numbers.

Run with:  pytest
"""

import torch

from aircraft.evaluate import AMBIGUOUS, group_accuracy, iff_decisions, topk_accuracy

# A pretend model with 4 variants. Two are look-alikes in the same family.
VOCAB = ["C-47", "DC-3", "F-16", "A320"]
FAMILY = {"C-47": "DC-3", "DC-3": "DC-3", "F-16": "F-16", "A320": "A320"}
IFF = {"C-47": "friend", "DC-3": "neutral", "F-16": "friend", "A320": "neutral"}

# Two images:
#  image 0: true C-47, model unsure between C-47 and DC-3 (says DC-3 slightly more)
#  image 1: true F-16, model confident
PROBS = torch.tensor([
    [0.40, 0.45, 0.05, 0.10],
    [0.02, 0.03, 0.90, 0.05],
])
TARGETS = torch.tensor([0, 2])


def test_topk():
    assert topk_accuracy(PROBS, TARGETS, k=1) == 0.5   # image 0 wrong at top-1
    assert topk_accuracy(PROBS, TARGETS, k=2) == 1.0   # but right within the top 2


def test_family_accuracy_sums_lookalikes():
    # Image 0: P(DC-3 family) = 0.40 + 0.45 = 0.85, the correct family.
    assert group_accuracy(PROBS, TARGETS, VOCAB, FAMILY) == 1.0


def test_iff_flags_split_decisions_as_ambiguous():
    # Image 0: friend = 0.40 + 0.05 = 0.45, neutral = 0.45 + 0.10 = 0.55.
    # Neither reaches 0.7, so it must be AMBIGUOUS. (This is the C-47 vs DC-3
    # case: same airframe, different IFF status, so shape alone can't decide.)
    labels, _ = iff_decisions(PROBS, VOCAB, IFF, min_confidence=0.7)
    assert labels == [AMBIGUOUS, "friend"]
