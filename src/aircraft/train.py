"""Training: build a fastai Learner and fine-tune a pretrained model.

"Fine-tuning" means starting from a model that has already learned general
visual features (edges, shapes, textures) on millions of images, then teaching
it our 100 aircraft classes. That is far faster and more accurate than training
from scratch.

FIRST DRAFT: we'll run and adjust this together once the data pipeline is confirmed.
"""

from pathlib import Path

from fastai.vision.all import (
    LabelSmoothingCrossEntropyFlat,
    Learner,
    accuracy,
    set_seed,
    vision_learner,
)

from .config import OUT_ROOT, Config


def build_learner(dls, cfg: Config) -> Learner:
    """Create a Learner = model + data + loss + optimizer, all in one object.

    `vision_learner` loads the pretrained timm backbone named in cfg.arch,
    removes its original 1000-class "head" and attaches a new head with one
    output per aircraft variant (it reads the class count from `dls`).
    """
    # Label smoothing: instead of "100% A320, 0% everything else", the target becomes
    # e.g. "90% A320, with 10% spread over all classes". That stops the model from
    # becoming overconfident, which often helps when classes look alike.
    # None means "use fastai's default", which is plain cross-entropy.
    loss = LabelSmoothingCrossEntropyFlat(eps=cfg.label_smoothing) if cfg.label_smoothing else None
    learn = vision_learner(dls, cfg.arch, loss_func=loss, metrics=accuracy)

    if cfg.mixed_precision:
        # Use 16-bit floats where it's safe: faster training, less GPU memory.
        learn = learn.to_fp16()

    # Under the hood this is all plain PyTorch:
    #   learn.model -> a torch.nn.Module
    #   learn.dls   -> wraps torch DataLoaders
    #   learn.loss_func, learn.opt -> loss function and optimizer
    # You can swap any of them for your own when you need more control.
    return learn


def train(learn: Learner, cfg: Config) -> Learner:
    """Fine-tune the model.

    `fine_tune` does two phases:
      1. 1 epoch with the pretrained backbone FROZEN (only the new head learns),
         so the random new head doesn't wreck the good pretrained weights.
      2. `cfg.epochs` epochs with everything UNFROZEN, using lower learning rates
         for early layers (discriminative learning rates) and the one-cycle schedule.

    In phase 2 the new head trains at up to base_lr / 2, and the pretrained backbone at
    that divided by cfg.lr_mult. A big lr_mult protects what the backbone already knows,
    but too big and it barely adapts to aircraft. fastai's default of 100 was far too
    big for mobilenetv4: in short tests (4 epochs, 224 px), validation accuracy was
    22.6% with 100, 31.9% with 10 and 37.3% with 3.
    """
    set_seed(cfg.seed, reproducible=True)
    learn.fine_tune(cfg.epochs, base_lr=cfg.base_lr, lr_mult=cfg.lr_mult)
    return learn


def save(learn: Learner, name: str = "model") -> Path:
    """Save the trained Learner to outputs/<name>.pkl.

    `learn.export` saves the model AND the data-processing recipe, so it can
    later be reloaded with `load_learner(path)` to make predictions.
    Back to fp32 first so the saved file works on any machine.
    """
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    path = OUT_ROOT / f"{name}.pkl"
    learn.to_fp32().export(path)
    return path
