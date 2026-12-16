"""Getting the data: download FGVC-Aircraft and build fastai DataLoaders.

The pipeline, start to finish:

    download_dataset()      -> fetches + unpacks the official tarball (once)
    load_split_df("train")  -> a table: one row per image (file path, label)
    get_dataloaders(cfg)    -> fastai DataLoaders that feed batches to the model

We use torchvision ONLY to download (it knows the official URL), then read the
dataset's own label files with pandas. That gives fastai plain file paths, which
is what its DataBlock API is designed for.
"""

from pathlib import Path

import pandas as pd
from fastai.vision.all import (
    CategoryBlock,
    ColReader,
    DataBlock,
    ImageBlock,
    PILImage,
    RandomResizedCrop,
    Transform,
    aug_transforms,
)

from .config import DATA_ROOT, Config

# Each image has a copyright banner along the bottom edge, this many pixels tall.
BANNER_HEIGHT = 20

# torchvision unpacks the dataset into this sub-folder of DATA_ROOT.
DATASET_DIRNAME = "fgvc-aircraft-2013b"


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------

def download_dataset(root: Path = DATA_ROOT) -> Path:
    """Download and unpack FGVC-Aircraft (~2.6 GB) if it isn't there yet.

    Returns the folder that contains `images/` and the label .txt files.
    Safe to call repeatedly: torchvision skips the download if the files exist.
    """
    from torchvision.datasets import FGVCAircraft  # imported here: only needed once

    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    FGVCAircraft(root=str(root), split="trainval", download=True)

    data_dir = root / DATASET_DIRNAME / "data"
    if not (data_dir / "images").exists():
        # If torchvision ever changes where it unpacks things, this tells you
        # exactly what to look for instead of failing mysteriously later.
        raise FileNotFoundError(
            f"Expected images in {data_dir / 'images'}. "
            f"Check what's inside {root} and update DATASET_DIRNAME."
        )
    return data_dir


# ---------------------------------------------------------------------------
# Reading the label files
# ---------------------------------------------------------------------------

def load_split_df(split: str, data_dir: Path | None = None) -> pd.DataFrame:
    """Return a table of the images in one official split.

    split: "train", "val", "trainval" or "test"

    The dataset's label files look like this (image id, then the variant name):
        1025794 707-320
        1340192 Cessna 172
    Variant names can contain spaces, so we split each line on the FIRST space only.
    """
    data_dir = Path(data_dir) if data_dir else DATA_ROOT / DATASET_DIRNAME / "data"
    label_file = data_dir / f"images_variant_{split}.txt"

    rows = []
    for line in label_file.read_text().splitlines():
        if not line.strip():
            continue  # skip blank lines
        image_id, label = line.split(" ", 1)
        rows.append({"path": str(data_dir / "images" / f"{image_id}.jpg"), "label": label})

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Custom transform: remove the copyright banner
# ---------------------------------------------------------------------------

class CropBanner(Transform):
    """Cut the bottom BANNER_HEIGHT pixels off each image.

    Why bother? The banner contains text such as the photographer's name. A model
    can latch onto shortcuts like that (e.g. "this photographer mostly shot
    Airbus") instead of learning what the aircraft looks like.

    `order = 0` makes fastai run this BEFORE resizing/cropping (which use order 1),
    so we always remove the real banner and not a scaled version of it.
    """

    order = 0

    # fastai calls `encodes` on each item. The type hint `PILImage` means
    # "only apply this to images", so labels pass through untouched.
    def encodes(self, img: PILImage) -> PILImage:
        width, height = img.size
        return img.crop((0, 0, width, height - BANNER_HEIGHT))


# ---------------------------------------------------------------------------
# DataLoaders
# ---------------------------------------------------------------------------

def get_dataloaders(cfg: Config, data_dir: Path | None = None):
    """Build fastai DataLoaders (training + validation) from a Config.

    Training images come from the "train" split, and validation images from
    cfg.valid_split ("val" during development, "test" for the final score).
    """
    if data_dir is None:
        data_dir = download_dataset()

    # Stack the two splits into one table, with a True/False column saying which
    # rows are validation. fastai's ColSplitter (below) reads that column.
    train_df = load_split_df("train", data_dir).assign(is_valid=False)
    valid_df = load_split_df(cfg.valid_split, data_dir).assign(is_valid=True)
    df = pd.concat([train_df, valid_df], ignore_index=True)

    # List every variant BEFORE sampling. By default fastai builds its class list from
    # the training images it sees. With a small sample, a variant can have no training
    # images left but still appear in validation, which crashes with a KeyError. It also
    # keeps the model at 100 outputs in smoke tests, same as in real runs.
    vocab = sorted(df["label"].unique())

    # Optionally use only a random fraction of the data (quick laptop debugging).
    if cfg.sample_frac < 1.0:
        df = df.sample(frac=cfg.sample_frac, random_state=cfg.seed).reset_index(drop=True)

    # The DataBlock is a "recipe" describing how to turn a row of `df` into a
    # (image, label) pair, and how to augment it.
    block = DataBlock(
        blocks=(ImageBlock, CategoryBlock(vocab=vocab)),  # input = image, target = one category
        get_x=ColReader("path"),                  # where to find the image file
        get_y=ColReader("label"),                 # where to find the label
        splitter=_col_splitter("is_valid"),       # train/valid split from our column
        # item_tfms: applied to each image individually, on the CPU.
        #   CropBanner removes the banner, then RandomResizedCrop picks a random
        #   region (training only, centre crop for validation) and resizes it.
        item_tfms=[CropBanner(), RandomResizedCrop(cfg.img_size, min_scale=0.5)],
        # batch_tfms: applied to whole batches on the GPU (fast). aug_transforms
        # adds flips, small rotations, zoom, lighting changes and so on, which
        # helps the model cope with real-world airport photos.
        batch_tfms=aug_transforms(size=cfg.img_size),
    )

    return block.dataloaders(df, bs=cfg.batch_size, seed=cfg.seed)


def _col_splitter(col: str):
    """Split a DataFrame into (train indexes, valid indexes) using a bool column.

    (fastai has a built-in ColSplitter. This tiny version is spelled out so you
    can see exactly what a "splitter" is: a function returning two lists.)
    """
    def splitter(df: pd.DataFrame):
        is_valid = df[col].to_numpy()
        return list(df.index[~is_valid]), list(df.index[is_valid])
    return splitter
