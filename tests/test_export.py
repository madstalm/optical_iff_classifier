"""Tests for export.py. They use a tiny untrained model and random images, so they
need no dataset, no GPU and no litert-torch. The .tflite conversion itself is
checked on Kaggle by 03_export.ipynb.

Run with:  pytest
"""

import json

import numpy as np
import pandas as pd
import pytest
import torch
from fastai.vision.all import (
    CategoryBlock, ColReader, DataBlock, ImageBlock, Learner, Normalize,
    CrossEntropyLossFlat, RandomResizedCrop, aug_transforms, create_head, load_learner,
)
from PIL import Image
from torch import nn

from aircraft import export
from aircraft.data import CropBanner, _col_splitter

# Deliberately NOT the ImageNet values, to prove the export reads them from the model.
MEAN, STD = [0.5, 0.4, 0.3], [0.2, 0.25, 0.3]


@pytest.fixture
def learn(tmp_path):
    """A Learner built like ours (same transforms, same fastai head), but tiny."""
    rng = np.random.default_rng(0)
    rows = []
    for i in range(8):
        path = tmp_path / f"{i}.png"
        # Non-square images, so a wrong resize order would be noticed.
        Image.fromarray(rng.integers(0, 256, (120, 200, 3), dtype=np.uint8)).save(path)
        rows.append({"path": str(path), "label": ["A320", "C-47"][i % 2], "is_valid": i >= 4})
    df = pd.DataFrame(rows)
    dls = DataBlock(
        blocks=(ImageBlock, CategoryBlock),
        get_x=ColReader("path"), get_y=ColReader("label"),
        splitter=_col_splitter("is_valid"),
        item_tfms=[CropBanner(), RandomResizedCrop(64, min_scale=0.5)],
        batch_tfms=[*aug_transforms(size=64), Normalize.from_stats(MEAN, STD)],
    ).dataloaders(df, bs=4, num_workers=0, device=torch.device("cpu"))
    torch.manual_seed(0)
    model = nn.Sequential(nn.Conv2d(3, 8, 3, stride=2), create_head(8, 2))
    learn = Learner(dls, model, loss_func=CrossEntropyLossFlat())
    learn.test_paths = list(df["path"])
    return learn


def run_app_model(learn):
    """The app route, using the PyTorch wrapper where the phone uses the .tflite."""
    model = export.make_app_model(learn)
    def run(pixels):
        with torch.no_grad():
            return model(torch.from_numpy(pixels))[0].numpy()
    return run


def test_settings_are_read_from_the_learner(learn):
    mean, std = export.get_normalization(learn)
    assert mean == pytest.approx(MEAN) and std == pytest.approx(STD)
    assert export.get_sizes(learn) == (64 + 16, 64)   # ceil(64*0.14/8)*8 = 16


def test_app_route_matches_fastai(learn):
    table = export.check_parity(learn, run_app_model(learn), learn.test_paths)
    assert len(table) == 8


def test_preprocessing_gives_the_same_pixels_as_fastai(learn):
    # Compare the model INPUTS directly. An untrained model hardly reacts to its
    # input, so comparing only its predictions could hide a preprocessing mistake.
    batch = learn.dls.test_dl(pd.DataFrame({"path": learn.test_paths}), bs=8).one_batch()[0]
    ours = np.concatenate([
        export.preprocess_for_app(export.open_without_banner(p), *export.get_sizes(learn))
        for p in learn.test_paths
    ])
    ours = (ours / 255 - np.array(MEAN)) / np.array(STD)          # what AppModel does inside
    theirs = batch.permute(0, 2, 3, 1).numpy()                    # NCHW -> NHWC
    assert np.abs(ours - theirs).max() < 1e-3


def test_parity_check_notices_a_wrong_model(learn):
    # A check that can never fail is worthless, so feed it a broken model.
    right = run_app_model(learn)
    with pytest.raises(AssertionError, match="Parity FAILED"):
        export.check_parity(learn, lambda px: right(px)[::-1], learn.test_paths)


def test_still_works_after_saving_and_loading(learn, tmp_path):
    # On Kaggle we start from the .pkl, so the settings must survive the round trip.
    paths = learn.test_paths
    learn.export(tmp_path / "m.pkl")
    loaded = load_learner(tmp_path / "m.pkl")
    export.check_parity(loaded, run_app_model(loaded), paths)


def test_metadata_and_test_case(learn, tmp_path):
    tax = pd.DataFrame({"variant": ["C-47", "A320"], "family": ["DC-3", "A320"],
                        "manufacturer": ["Douglas", "Airbus"], "iff": ["friend", "neutral"]})
    export.write_metadata(learn, tax, tmp_path)
    export.write_test_case(learn, run_app_model(learn), learn.test_paths[0], tmp_path)

    assert (tmp_path / "labels.txt").read_text().splitlines() == ["A320", "C-47"]
    assert json.loads((tmp_path / "model_spec.json").read_text())["resize_size"] == 80
    probs = json.loads((tmp_path / "test_expected.json").read_text())["probabilities"]
    assert sum(probs) == pytest.approx(1, abs=1e-5)

    with pytest.raises(ValueError, match="missing"):
        export.write_metadata(learn, tax[:1], tmp_path)
