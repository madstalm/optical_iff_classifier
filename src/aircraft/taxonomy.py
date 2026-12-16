"""Taxonomy: how the 100 variants group into families, manufacturers and IFF groups.

FGVC-Aircraft labels every image at three levels, from finest to coarsest:

    variant       e.g. "C-47", "DC-3", "737-800"       (100 classes, what we train on)
    family        e.g. "DC-3", "Boeing 737"            (70 classes)
    manufacturer  e.g. "Douglas Aircraft Company"      (30 classes)

The dataset doesn't ship a variant -> family table directly, but it labels every
image at all three levels, so we build the table by matching image ids.

On top of that we add our OWN column, `iff`, which YOU fill in. It assigns each
variant to a group such as "friend" or "foe". The group names are up to you;
the evaluation code works with any names.

Typical workflow (on your laptop, once the dataset is downloaded):

    python -m aircraft.taxonomy          # writes src/aircraft/iff_mapping.csv
    # ...open the CSV in Excel/VS Code, fill in the `iff` column, save...
    git add src/aircraft/iff_mapping.csv && git commit -m "IFF mapping" && git push

Because the CSV lives inside the package, Kaggle gets it with `pip install`.
"""

from importlib import resources
from pathlib import Path

import pandas as pd

from .config import DATA_ROOT
from .data import DATASET_DIRNAME

# Where the mapping file lives inside the package (next to this .py file).
MAPPING_FILENAME = "iff_mapping.csv"
PACKAGE_DIR = Path(__file__).parent

# The three label levels, and the label-file prefix the dataset uses for each.
LEVELS = ["variant", "family", "manufacturer"]
SPLITS = ["trainval", "test"]  # together these cover every image


def _read_labels(data_dir: Path, level: str) -> pd.DataFrame:
    """Read every image's label at one level -> table with columns (image_id, <level>)."""
    rows = []
    for split in SPLITS:
        for line in (data_dir / f"images_{level}_{split}.txt").read_text().splitlines():
            if line.strip():
                image_id, label = line.split(" ", 1)  # labels can contain spaces
                rows.append({"image_id": image_id, level: label})
    return pd.DataFrame(rows)


def build_taxonomy(data_dir: Path | None = None) -> pd.DataFrame:
    """Return one row per variant with its family and manufacturer.

    Columns: variant, family, manufacturer (sorted by manufacturer, then family).
    """
    data_dir = Path(data_dir) if data_dir else DATA_ROOT / DATASET_DIRNAME / "data"

    # Read the three label tables and join them on image_id
    # (like a spreadsheet VLOOKUP, or a SQL JOIN).
    df = _read_labels(data_dir, "variant")
    for level in ["family", "manufacturer"]:
        df = df.merge(_read_labels(data_dir, level), on="image_id")

    # Many images share a variant, so keep one row per unique combination.
    tax = df[LEVELS].drop_duplicates()

    # Sanity check: each variant should belong to exactly ONE family.
    # If this ever fails, the dataset isn't shaped the way we assume.
    dupes = tax["variant"][tax["variant"].duplicated()]
    if len(dupes):
        raise ValueError(f"Variants with more than one family/manufacturer: {sorted(set(dupes))}")

    return tax.sort_values(["manufacturer", "family", "variant"]).reset_index(drop=True)


def write_iff_template(data_dir: Path | None = None, overwrite: bool = False) -> Path:
    """Write src/aircraft/iff_mapping.csv with an EMPTY `iff` column for you to fill in.

    Refuses to overwrite an existing file unless overwrite=True, so it can't
    accidentally wipe out the IFF assignments you've already typed in.
    """
    path = PACKAGE_DIR / MAPPING_FILENAME
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} already exists. Pass overwrite=True to replace it.")

    tax = build_taxonomy(data_dir)
    tax["iff"] = ""  # <- you fill this in, e.g. "friend" / "foe"
    tax.to_csv(path, index=False)
    return path


def load_taxonomy(data_dir: Path | None = None) -> pd.DataFrame:
    """Load the taxonomy, using your filled-in CSV if it exists.

    - If src/aircraft/iff_mapping.csv is in the package, use it (has the `iff` column).
    - Otherwise build it from the dataset files (family/manufacturer only, `iff` empty).
    Either way the result has columns: variant, family, manufacturer, iff.
    """
    packaged = resources.files("aircraft").joinpath(MAPPING_FILENAME)
    if packaged.is_file():
        # keep_default_na=False: read empty cells as "" instead of NaN (simpler to check).
        with packaged.open() as f:
            return pd.read_csv(f, keep_default_na=False)

    tax = build_taxonomy(data_dir)
    tax["iff"] = ""
    return tax


# Lets you run this file as a command:  python -m aircraft.taxonomy
if __name__ == "__main__":
    out = write_iff_template()
    print(f"Wrote {out}")
    print("Next: fill in the `iff` column, then commit and push the file.")
