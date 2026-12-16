"""Quick tests for data.py, run them with:  pytest

These use tiny fake files, so they run in about a second and need no GPU and
no dataset download. They check our own logic (parsing labels, cropping the
banner), not fastai itself.
"""

from PIL import Image

from aircraft.config import load_config
from aircraft.data import BANNER_HEIGHT, CropBanner, get_dataloaders, load_split_df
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


def test_every_config_file_loads():
    # Catches a typo in a config now, rather than minutes into a Kaggle run.
    import timm
    from aircraft.taxonomy import PACKAGE_DIR

    files = list((PACKAGE_DIR / "configs").glob("*.yaml"))
    assert files
    for f in files:
        cfg = load_config(f.stem)
        assert timm.is_model(cfg.arch), f"{f.name}: timm has no model {cfg.arch}"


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


def test_small_samples_keep_every_class(tmp_path):
    # 5 variants with 1 training + 1 validation image each. Sampling half of the rows
    # leaves some variants in validation only, which used to crash.
    (tmp_path / "images").mkdir()
    names = [f"V{i}" for i in range(5)]
    for split, start in [("train", 0), ("val", 5)]:
        lines = [f"{start + i:04d} {name}" for i, name in enumerate(names)]
        (tmp_path / f"images_variant_{split}.txt").write_text("\n".join(lines))
        for i in range(5):
            Image.new("RGB", (60, 60)).save(tmp_path / "images" / f"{start + i:04d}.jpg")

    for seed in range(5):
        cfg = load_config("baseline", img_size=32, batch_size=1, sample_frac=0.5, seed=seed)
        dls = get_dataloaders(cfg, tmp_path)
        assert list(dls.vocab) == names
        for i in range(len(dls.valid_ds)):
            dls.valid_ds[i]   # looks up the label: this is the line that raised KeyError
