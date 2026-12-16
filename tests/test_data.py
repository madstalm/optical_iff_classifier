"""Quick tests for data.py, run them with:  pytest

These use tiny fake files, so they run in about a second and need no GPU and
no dataset download. They check our own logic (parsing labels, cropping the
banner), not fastai itself.
"""

from PIL import Image

from aircraft.config import load_config
from aircraft.data import BANNER_HEIGHT, CropBanner, load_split_df
from fastai.vision.all import PILImage


def test_load_split_df_handles_spaces_in_labels(tmp_path):
    # Arrange: write a tiny fake label file, like the real dataset's.
    (tmp_path / "images_variant_train.txt").write_text("0001 707-320\n0002 Cessna 172\n")

    # Act
    df = load_split_df("train", data_dir=tmp_path)

    # Assert: two rows, and the multi-word label was kept whole.
    assert list(df["label"]) == ["707-320", "Cessna 172"]
    assert df["path"][1].endswith("images/0002.jpg") or df["path"][1].endswith("images\\0002.jpg")


def test_crop_banner_removes_bottom_rows():
    img = PILImage(Image.new("RGB", (100, 80)))
    cropped = CropBanner()(img)
    assert cropped.size == (100, 80 - BANNER_HEIGHT)


def test_load_config_overrides_and_typos():
    cfg = load_config("baseline", epochs=1)
    assert cfg.epochs == 1

    # A misspelled key should raise an error, not be silently ignored.
    try:
        load_config("baseline", epoch=1)
    except ValueError:
        pass
    else:
        raise AssertionError("expected a ValueError for an unknown key")
