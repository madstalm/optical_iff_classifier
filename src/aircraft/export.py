"""Export: turn the trained fastai model into files the Android app can use.

WHY THIS STEP EXISTS
The `.pkl` that fastai saves is a pickled Python object: only Python + fastai can
open it. A phone has neither, so we convert the network itself to a `.tflite` file,
the format read by LiteRT (Google's on-device runtime, formerly "TensorFlow Lite").

    outputs/convnext_tiny_320.pkl
        -> AppModel            our wrapper: pixels in, probabilities out
        -> classifier.tflite   converted by Google's `litert-torch`
        -> check_parity()      proves both give the same answers

WHERE IT RUNS
`litert-torch` only supports Linux, so the conversion runs on Kaggle
(notebooks/export/03_export.ipynb, CPU only, so it costs no GPU quota).
Everything else in this file also works on Windows.

THE INPUT CONTRACT (what the app must feed the model)
    shape   [1, img_size, img_size, 3]   batch, height, width, RGB  ("NHWC")
    values  plain pixel values 0..255, as 32-bit floats
Scaling, normalization and softmax happen INSIDE the model, so the app can't get
them wrong. The one thing left for the app is resizing: see `preprocess_for_app`.
"""

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from fastai.vision.all import Learner, Normalize, RandomResizedCrop
from PIL import Image
from torch import nn

from .data import BANNER_HEIGHT

# File names the Android app looks for in android/app/src/main/assets/.
MODEL_FILE = "classifier.tflite"
LABELS_FILE = "labels.txt"
IFF_FILE = "iff_mapping.csv"
SPEC_FILE = "model_spec.json"
TEST_IMAGE_FILE = "test_image.png"
TEST_EXPECTED_FILE = "test_expected.json"


# ---------------------------------------------------------------------------
# 1. The wrapper: pixels in, probabilities out
# ---------------------------------------------------------------------------

class _GlobalMaxPool(nn.Module):
    """Max over height and width. Same result as nn.AdaptiveMaxPool2d(1)."""

    def forward(self, x):
        return x.amax(dim=(2, 3), keepdim=True)


class _GlobalAvgPool(nn.Module):
    """Mean over height and width. Same result as nn.AdaptiveAvgPool2d(1)."""

    def forward(self, x):
        return x.mean(dim=(2, 3), keepdim=True)


def _simplify_pools(module: nn.Module) -> None:
    """Swap adaptive pooling layers for the plain max/mean versions above.

    Adaptive pooling can produce any output size, which makes it a complicated
    operation to convert. fastai's head only uses output size 1, which is just "the
    max (or mean) of everything", and converters handle those easily.
    """
    simple = {nn.AdaptiveMaxPool2d: _GlobalMaxPool, nn.AdaptiveAvgPool2d: _GlobalAvgPool}
    for name, child in module.named_children():
        if type(child) in simple and child.output_size in (1, (1, 1)):
            setattr(module, name, simple[type(child)]())
        else:
            _simplify_pools(child)


class AppModel(nn.Module):
    """The trained network plus the pre/post-processing the app would otherwise do."""

    def __init__(self, model: nn.Module, mean, std):
        super().__init__()
        # Work on a copy, so exporting never changes the model you passed in.
        # .float() = 32-bit numbers (training may have used 16-bit).
        self.model = copy.deepcopy(model).cpu().float().eval()
        _simplify_pools(self.model)

        # Buffers are constants stored with the model (not trained).
        # The shape [1, 3, 1, 1] lines up with [batch, channel, height, width].
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1))

    def forward(self, pixels):
        # Android stores pixels as rows of RGB triples (channels LAST), while
        # PyTorch wants channels FIRST, so reorder: [N,H,W,C] -> [N,C,H,W].
        x = pixels.permute(0, 3, 1, 2)
        x = x / 255.0                       # 0..255 -> 0..1, as fastai does
        x = (x - self.mean) / self.std      # same normalization as in training
        return self.model(x).softmax(dim=1)  # raw scores -> probabilities


# ---------------------------------------------------------------------------
# 2. Reading the settings back out of the Learner
# ---------------------------------------------------------------------------
# We ask the saved Learner what it was trained with instead of assuming. That way
# a new model with a different size or normalization still exports correctly.

def get_normalization(learn: Learner) -> tuple[list, list]:
    """Return the (mean, std) the Learner normalizes images with."""
    for tfm in learn.dls.valid.after_batch.fs:
        if isinstance(tfm, Normalize):
            return tfm.mean.flatten().tolist(), tfm.std.flatten().tolist()
    raise ValueError("No Normalize transform found in this Learner.")


def get_sizes(learn: Learner) -> tuple[int, int]:
    """Return (resize_size, img_size) used for validation images, e.g. (368, 320).

    fastai's RandomResizedCrop treats validation images like this:
      1. squash the WHOLE image to resize_size x resize_size (aspect ratio is lost!)
      2. cut img_size x img_size out of the centre
    where resize_size is about 14% bigger than img_size (its `val_xtra` setting).
    """
    for tfm in learn.dls.valid.after_item.fs:
        if isinstance(tfm, RandomResizedCrop):
            img_size = tfm.size[0]
            if tfm.size[1] != img_size:
                raise ValueError(f"Only square inputs are supported, got {tfm.size}")
            # Same formula as fastai: the extra is rounded up to a multiple of 8.
            extra = int(np.ceil(img_size * tfm.val_xtra / 8) * 8)
            return img_size + extra, img_size
    raise ValueError("No RandomResizedCrop transform found in this Learner.")


def make_app_model(learn: Learner) -> AppModel:
    """Wrap the Learner's network for export."""
    mean, std = get_normalization(learn)
    return AppModel(learn.model, mean, std).eval()


# ---------------------------------------------------------------------------
# 3. Preprocessing: the Python twin of the app's Preprocessor.kt
# ---------------------------------------------------------------------------

def preprocess_for_app(img: Image.Image, resize_size: int, img_size: int) -> np.ndarray:
    """Turn a photo into model input. The Kotlin code must do EXACTLY this.

    Returns float32 pixels 0..255 with shape [1, img_size, img_size, 3].
    """
    # Squash to a square. Pillow's BILINEAR averages over all the pixels it
    # shrinks away. Android's built-in scaling does not, which is why the app has
    # its own resize function.
    img = img.convert("RGB").resize((resize_size, resize_size), Image.Resampling.BILINEAR)
    offset = (resize_size - img_size) // 2
    img = img.crop((offset, offset, offset + img_size, offset + img_size))
    return np.asarray(img, dtype=np.float32)[None]  # [None] adds the batch dimension


def open_without_banner(path) -> Image.Image:
    """Open a DATASET image and cut off its copyright banner, as training does.

    Phone photos have no banner, so the app skips this.
    """
    img = Image.open(path).convert("RGB")
    return img.crop((0, 0, img.width, img.height - BANNER_HEIGHT))


# ---------------------------------------------------------------------------
# 4. Convert and run
# ---------------------------------------------------------------------------

def convert_to_tflite(app_model: AppModel, img_size: int, path: Path) -> Path:
    """Convert the wrapped model to a .tflite file. Linux only (use Kaggle)."""
    try:
        import litert_torch  # imported here so the rest of this file works on Windows
    except ImportError as e:
        raise ImportError(
            "litert-torch isn't installed. It only supports Linux, so run the export "
            "on Kaggle with notebooks/export/03_export.ipynb."
        ) from e

    # The converter runs the model once on this example to record every operation.
    # Only its shape and type matter, not the values.
    sample = (torch.zeros(1, img_size, img_size, 3),)
    litert_torch.convert(app_model, sample).export(str(path))
    return path


class TFLiteModel:
    """Runs a .tflite file in Python, using the same LiteRT engine as the phone.

    Needs `pip install ai-edge-litert` (works on Windows too).
    """

    def __init__(self, path):
        from ai_edge_litert.interpreter import Interpreter

        self.interpreter = Interpreter(model_path=str(path))
        self.interpreter.allocate_tensors()
        self.input = self.interpreter.get_input_details()[0]
        self.output = self.interpreter.get_output_details()[0]

    def __call__(self, pixels: np.ndarray) -> np.ndarray:
        """pixels [1, H, W, 3] -> probabilities [n_classes]"""
        self.interpreter.set_tensor(self.input["index"], pixels)
        self.interpreter.invoke()
        return self.interpreter.get_tensor(self.output["index"])[0]


# ---------------------------------------------------------------------------
# 5. Parity: does the exported model agree with the original?
# ---------------------------------------------------------------------------

def check_parity(learn: Learner, run_model, paths, tolerance: float = 1e-3) -> pd.DataFrame:
    """Compare fastai's own predictions with the app's route, image by image.

        fastai route:  file -> fastai transforms -> learn.model -> probabilities
        app route:     file -> preprocess_for_app -> run_model  -> probabilities

    The routes share no preprocessing code, so this catches preprocessing mistakes
    as well as conversion mistakes.

    run_model: a function from pixels [1, H, W, 3] to probabilities [n_classes],
               e.g. TFLiteModel("classifier.tflite").
    Returns one row per image. Raises AssertionError if any image disagrees.
    """
    paths = [str(p) for p in paths]
    resize_size, img_size = get_sizes(learn)
    vocab = list(learn.dls.vocab)

    # test_dl applies the validation transforms. Our DataBlock reads file names
    # from a column called "path", so we hand it a table with that column.
    dl = learn.dls.test_dl(pd.DataFrame({"path": paths}), bs=8, num_workers=0)
    with learn.no_bar(), learn.no_logging():
        expected = learn.get_preds(dl=dl)[0].numpy()

    rows = []
    for path, want in zip(paths, expected):
        got = run_model(preprocess_for_app(open_without_banner(path), resize_size, img_size))
        rows.append({
            "image": Path(path).name,
            "fastai": vocab[want.argmax()],
            "app": vocab[got.argmax()],
            "confidence": float(want.max()),
            "max_diff": float(np.abs(want - got).max()),
        })
    table = pd.DataFrame(rows)

    bad = table[(table["fastai"] != table["app"]) | (table["max_diff"] > tolerance)]
    if len(bad):
        raise AssertionError(f"Parity FAILED on {len(bad)}/{len(table)} images:\n{bad}")
    print(f"Parity OK on {len(table)} images. Largest difference: {table['max_diff'].max():.1e}")
    return table


# ---------------------------------------------------------------------------
# 6. Writing the small files next to the model
# ---------------------------------------------------------------------------

def write_metadata(learn: Learner, taxonomy: pd.DataFrame, out_dir: Path) -> None:
    """Write labels.txt, iff_mapping.csv and model_spec.json."""
    vocab = list(learn.dls.vocab)
    resize_size, img_size = get_sizes(learn)

    # Line number = output position, so the app can turn "output 37" into "A320".
    (out_dir / LABELS_FILE).write_text("\n".join(vocab) + "\n", encoding="utf-8")

    missing = sorted(set(vocab) - set(taxonomy["variant"]))
    if missing:
        raise ValueError(f"These variants are missing from the IFF table: {missing}")
    # The app splits CSV lines on commas, so no cell may contain one.
    if taxonomy.astype(str).apply(lambda col: col.str.contains('[,"]')).any().any():
        raise ValueError("iff_mapping.csv cells must not contain commas or quotes.")
    taxonomy.to_csv(out_dir / IFF_FILE, index=False, encoding="utf-8")
    if not taxonomy["iff"].any():
        print("NOTE: the `iff` column is empty, so the app can't make friend/foe calls yet.")

    spec = {
        "resize_size": resize_size,   # squash the whole image to this square first...
        "img_size": img_size,         # ...then cut this square out of the centre
        "input": "float32 [1, img_size, img_size, 3], RGB, values 0..255",
        "output": "float32 [1, n_classes], probabilities in labels.txt order",
        "n_classes": len(vocab),
    }
    (out_dir / SPEC_FILE).write_text(json.dumps(spec, indent=2), encoding="utf-8")


def write_test_case(learn: Learner, run_model, path, out_dir: Path) -> None:
    """Save one image + the expected probabilities, so the APP can check itself."""
    img = open_without_banner(path)
    # Rebuild the image from bare pixels. This drops any colour profile stored in the
    # photo, which Android would apply (changing the colours) but Pillow ignores.
    img = Image.fromarray(np.asarray(img))
    # PNG is lossless, so phone and laptop decode exactly the same pixels.
    # (Two JPEG decoders can differ slightly.)
    img.save(out_dir / TEST_IMAGE_FILE)
    probs = run_model(preprocess_for_app(img, *get_sizes(learn)))
    (out_dir / TEST_EXPECTED_FILE).write_text(
        json.dumps({"source": Path(path).name, "probabilities": [float(p) for p in probs]}),
        encoding="utf-8",
    )


# ---------------------------------------------------------------------------
# 7. One call that does everything
# ---------------------------------------------------------------------------

def export_for_android(learn: Learner, taxonomy: pd.DataFrame, image_paths, out_dir) -> pd.DataFrame:
    """Create every file the app needs in out_dir, and check them.

    image_paths: ~20 VALIDATION images (leave the test split alone).
    Returns the parity table.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _, img_size = get_sizes(learn)

    write_metadata(learn, taxonomy, out_dir)
    path = convert_to_tflite(make_app_model(learn), img_size, out_dir / MODEL_FILE)
    print(f"Wrote {path} ({path.stat().st_size / 1e6:.1f} MB)")

    tflite = TFLiteModel(path)
    table = check_parity(learn, tflite, image_paths)

    # For the app's built-in test, use an image the model is only fairly sure about
    # (near 60%). At 99.9%, small preprocessing mistakes barely change the result, so
    # the test would pass even when something is wrong.
    pick = (table["confidence"] - 0.6).abs().idxmin()
    write_test_case(learn, tflite, list(image_paths)[pick], out_dir)
    return table
