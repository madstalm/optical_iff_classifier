"""Evaluation: how good is the model, at the levels we actually care about?

Plain variant accuracy is harsh for our purpose. Calling a C-47 a "DC-3" counts
as fully wrong, even though for IFF it may not matter. So we measure:

    variant accuracy  - exact variant correct (what training reports)
    top-3 accuracy    - true variant is among the model's 3 best guesses
    family accuracy   - correct family (e.g. "Boeing 737"), however the variant is called
    IFF accuracy      - correct IFF group, with an "ambiguous" option (see below)

THE KEY IDEA: group probabilities by summing.
The model outputs one probability per variant (100 numbers adding up to 1).
To get the probability of a GROUP (a family, or "friend"), we add up the
probabilities of every variant in that group. For example, if the model says
    C-47: 0.40   DC-3: 0.35   DC-6: 0.10   other: 0.15
then P(family "DC-3") = 0.40 + 0.35 = 0.75, which is confident, even though no single
variant reached 0.5. That's exactly your "confused, but only between similar
aircraft" situation, handled automatically.

In code, the summing is a matrix multiplication:
    group_probs = variant_probs @ M
where M[i, g] = 1 if variant i belongs to group g, else 0.
"""

import numpy as np
import pandas as pd
import torch
from fastai.vision.all import ClassificationInterpretation, Learner

# The label used when the IFF decision isn't confident enough.
AMBIGUOUS = "ambiguous"


# ---------------------------------------------------------------------------
# Getting predictions
# ---------------------------------------------------------------------------

def get_predictions(learn: Learner, tta: bool = False):
    """Run the model on the whole validation set.

    Returns (probs, targets):
        probs   - tensor [n_images, n_variants], each row sums to 1
        targets - tensor [n_images], the true variant's index

    tta=True uses test-time augmentation: each image is predicted several times
    with small random changes (flips, crops), and the results are averaged.
    It's slower but often a little more accurate. Try it and compare.
    """
    if tta:
        probs, targets = learn.tta()
    else:
        probs, targets = learn.get_preds()
    return probs, targets


# ---------------------------------------------------------------------------
# Grouping helpers
# ---------------------------------------------------------------------------

def group_matrix(vocab, variant_to_group: dict) -> tuple[torch.Tensor, list]:
    """Build the 0/1 matrix M that maps variants to groups.

    vocab            - the model's class names, in output order (learn.dls.vocab)
    variant_to_group - dict like {"C-47": "DC-3", "DC-3": "DC-3", ...}

    Returns (M, group_names), where M has shape [n_variants, n_groups].
    Variants missing from the dict belong to no group (their row is all 0).
    """
    group_names = sorted({g for g in variant_to_group.values() if g})
    col = {g: j for j, g in enumerate(group_names)}
    M = torch.zeros(len(vocab), len(group_names))
    for i, variant in enumerate(vocab):
        g = variant_to_group.get(variant)
        if g:
            M[i, col[g]] = 1.0
    return M, group_names


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def topk_accuracy(probs: torch.Tensor, targets: torch.Tensor, k: int = 3) -> float:
    """Fraction of images whose true variant is among the k highest probabilities."""
    topk = probs.topk(k, dim=1).indices                # [n, k] indexes of the best k
    hit = (topk == targets.unsqueeze(1)).any(dim=1)    # is the true index among them?
    return hit.float().mean().item()


def group_accuracy(probs, targets, vocab, variant_to_group: dict) -> float:
    """Accuracy at a group level (family, manufacturer, ...), using summed probabilities.

    Images whose true variant has no group are skipped.
    """
    M, _ = group_matrix(vocab, variant_to_group)
    group_probs = probs @ M                        # [n, n_groups]
    pred_group = group_probs.argmax(dim=1)         # best group per image
    true_group = M[targets].argmax(dim=1)          # each true variant's group (its 1-column)
    has_group = M[targets].sum(dim=1) > 0          # skip variants with no group
    return (pred_group == true_group)[has_group].float().mean().item()


def iff_decisions(probs, vocab, variant_to_iff: dict, min_confidence: float = 0.7):
    """Turn variant probabilities into IFF calls. This is the same logic the app will use.

    For each image: sum probabilities per IFF group, pick the biggest group, and
    if its total is below `min_confidence`, call it AMBIGUOUS instead of guessing.

    Returns (labels, confidences): a list of strings and a numpy array.
    """
    M, groups = group_matrix(vocab, variant_to_iff)
    group_probs = probs @ M
    conf, idx = group_probs.max(dim=1)
    labels = [groups[i] if c >= min_confidence else AMBIGUOUS
              for i, c in zip(idx.tolist(), conf.tolist())]
    return labels, conf.numpy()


def iff_report(probs, targets, vocab, variant_to_iff: dict, min_confidence: float = 0.7) -> dict:
    """Score the IFF decisions. Reports three numbers, because they trade off:

    coverage          - fraction of images where we made a call (not ambiguous)
    accuracy_on_calls - of those calls, fraction correct   <- the one to keep HIGH
    wrong_calls       - fraction of ALL images where we confidently said the wrong group
                        (for IFF, a confident wrong answer is the worst outcome)

    Raising `min_confidence` gives fewer calls but more trustworthy ones.
    """
    if not any(variant_to_iff.values()):  # nothing filled in yet
        return {"note": "No IFF groups assigned yet. Fill in the `iff` column of iff_mapping.csv."}

    labels, _ = iff_decisions(probs, vocab, variant_to_iff, min_confidence)
    truth = [variant_to_iff.get(vocab[t], "") for t in targets.tolist()]

    # Only score images whose true variant has an IFF group assigned.
    pairs = [(p, t) for p, t in zip(labels, truth) if t]
    if not pairs:
        return {"note": "No IFF groups assigned yet. Fill in the `iff` column of iff_mapping.csv."}

    called = [(p, t) for p, t in pairs if p != AMBIGUOUS]
    n = len(pairs)
    return {
        "min_confidence": min_confidence,
        "images_scored": n,
        "coverage": len(called) / n,
        "accuracy_on_calls": (sum(p == t for p, t in called) / len(called)) if called else float("nan"),
        "wrong_calls": sum(p != t for p, t in called) / n,
    }


# ---------------------------------------------------------------------------
# One call that prints everything
# ---------------------------------------------------------------------------

def full_report(learn: Learner, taxonomy: pd.DataFrame, tta: bool = False,
                thresholds=(0.5, 0.7, 0.9)) -> dict:
    """Compute and print every metric. Returns them as a dict too (handy for logging).

    taxonomy: table with columns variant, family, manufacturer, iff
              (from aircraft.taxonomy.load_taxonomy()).
    """
    probs, targets = get_predictions(learn, tta=tta)
    vocab = list(learn.dls.vocab)

    to_family = dict(zip(taxonomy["variant"], taxonomy["family"]))
    to_maker = dict(zip(taxonomy["variant"], taxonomy["manufacturer"]))
    to_iff = dict(zip(taxonomy["variant"], taxonomy["iff"]))

    results = {
        "variant_acc": (probs.argmax(dim=1) == targets).float().mean().item(),
        "top3_acc": topk_accuracy(probs, targets, k=3),
        "family_acc": group_accuracy(probs, targets, vocab, to_family),
        "manufacturer_acc": group_accuracy(probs, targets, vocab, to_maker),
    }

    print(f"{'TTA' if tta else 'No TTA'} | {len(targets)} validation images")
    for name, value in results.items():
        print(f"  {name:<18} {value:.2%}")

    # IFF at a few confidence thresholds, so you can see the trade-off.
    results["iff"] = []
    print("\nIFF (summed probabilities):")
    for t in thresholds:
        r = iff_report(probs, targets, vocab, to_iff, min_confidence=t)
        results["iff"].append(r)
        if "note" in r:
            print("  " + r["note"])
            break
        print(f"  threshold {t:.2f}: coverage {r['coverage']:.1%}, "
              f"accuracy on calls {r['accuracy_on_calls']:.1%}, wrong calls {r['wrong_calls']:.1%}")
    return results


def confusion_report(learn: Learner, top_n: int = 15):
    """Print the most-confused variant pairs and return the Interpretation object.

    From the returned object you can also call, in a notebook:
        interp.plot_top_losses(9)      # images the model was most confidently wrong about
        interp.plot_confusion_matrix() # 100x100, so big, but sometimes revealing
    """
    interp = ClassificationInterpretation.from_learner(learn)
    print(f"Top {top_n} confusions (actual, predicted, count):")
    for actual, predicted, count in interp.most_confused()[:top_n]:
        print(f"  {actual:>20}  ->  {predicted:<20} x{count}")
    return interp
