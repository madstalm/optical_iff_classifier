# Aircraft Classifier (FGVC-Aircraft)

A fine-grained image classifier that identifies aircraft **variants** (e.g. "737-800",
"A320", "Cessna 172") from photos. It is trained on the
[FGVC-Aircraft dataset](https://www.robots.ox.ac.uk/~vgg/data/fgvc-aircraft/) with
fastai + timm, and the end goal is an Android app to try at a local airport.

> CS 470 final project.

---

## How this project is organized

```
optical_iff_deep_learning/
├── README.md                 <- you are here
├── pyproject.toml            <- makes src/aircraft an installable Python package
├── .gitignore
├── src/aircraft/             <- THE REAL CODE lives here, as plain .py files
│   ├── __init__.py
│   ├── config.py             <- finds paths (laptop vs Kaggle) and loads settings
│   ├── configs/*.yaml        <- hyperparameters, one file per experiment
│   ├── data.py               <- downloads the dataset and builds fastai DataLoaders
│   ├── train.py              <- builds the model and trains it
│   ├── evaluate.py           <- accuracy + "which aircraft get confused?"
│   └── export.py             <- converts the model for Android and checks the result
├── notebooks/
│   ├── 01_explore_data.ipynb <- look at the data; runs fine on your laptop
│   ├── 02_train.ipynb        <- thin "driver" notebook that runs on Kaggle
│   ├── kernel-metadata.json  <- tells the Kaggle CLI which notebook to upload
│   └── export/03_export.ipynb <- makes the phone's model files (Kaggle, no GPU)
├── scripts/push_to_kaggle.ps1 <- upload a notebook to Kaggle (.sh = the bash version)
├── scripts/get_android_assets.ps1 <- download the exported model into the app
├── tests/                    <- quick sanity checks you can run locally
├── android/                  <- the phone app (see android/README.md)
├── data/                     <- (created automatically, NOT in git) the dataset
└── outputs/                  <- (created automatically, NOT in git) trained models
```

**Main idea:** the logic is in `src/aircraft/*.py`, and the notebooks only
*call* those functions. Code in `.py` files is easy to read, test, and diff in git, and
the same code runs on both your laptop and Kaggle.

---

## How the laptop, GitHub and Kaggle fit together

```
   your laptop  ──git push──>  GitHub  ──pip install git+...──>  Kaggle notebook
        │                                                            ▲
        └──────────── scripts/push_to_kaggle.sh (uploads 02_train) ──┘
```

1. Edit code on your laptop.
2. `git commit` + `git push` to GitHub. **Do this every time.** Kaggle installs the code
   from GitHub, so anything you haven't pushed won't exist there.
3. Run `scripts/push_to_kaggle.sh` (or edit the notebook in the Kaggle web editor).
4. On Kaggle, the first cell of `02_train.ipynb` runs
   `pip install git+https://github.com/<you>/optical_iff_classifier.git`, then trains.

The dataset and trained models are **not** shared through git. Each machine downloads
the dataset itself, and trained models are downloaded from Kaggle's output tab
(or with `kaggle kernels output`).

---

## One-time setup

### 1. GitHub
1. Create an empty repo on GitHub called `aircraft-classifier` (no README, since we have one).
   Making it **public** is simplest, because then Kaggle can install it without a password.
2. In this folder:
   ```bash
   git init
   git add .
   git commit -m "Project skeleton"
   git branch -M main
   git remote add origin https://github.com/<YOUR_USERNAME>/optical_iff_classifier.git
   git push -u origin main
   ```
3. Replace every `<YOUR_USERNAME>` in this repo with your GitHub username.
   (Search the project for `YOUR_USERNAME`. It appears in `02_train.ipynb`.)

### 2. Local Python environment
Use a virtual environment so this project's packages don't clash with anything else.

```bash
# from the project folder
python -m venv .venv
# Windows:  .venv\Scripts\activate
# Mac/Linux: source .venv/bin/activate

# 1) Install PyTorch FIRST, with CUDA so your GTX 1650 is used.
#    Get the exact command for your system from https://pytorch.org/get-started/locally/
#    (pick: Stable / your OS / Pip / Python / a CUDA version your driver supports).
#    Check your driver with:  nvidia-smi

# 2) Install this project in "editable" mode, plus the dev tools.
#    Editable (-e) means edits to src/aircraft/*.py take effect immediately.
pip install -e ".[dev]"

# 3) Make git strip notebook outputs automatically (keeps the repo small and diffs clean)
nbstripout --install
```

Check that PyTorch can see the GPU:
```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

### 3. Kaggle
1. Create an account and **verify your phone number** (required for GPU + Internet).
2. Kaggle → Settings → API → **Create New Token**. This downloads `kaggle.json`.
   Put it in `~/.kaggle/kaggle.json` (Windows: `C:\Users\<you>\.kaggle\kaggle.json`).
   **Never commit this file.** It's a password. `.gitignore` already blocks it.
   (Kaggle sometimes changes its token setup, so if this doesn't match what you see,
   follow the instructions on that settings page.)
3. Edit `notebooks/kernel-metadata.json` and set your Kaggle username in `"id"`.
4. Push the notebook: `bash scripts/push_to_kaggle.sh`
5. Open it on kaggle.com and check **Settings → Accelerator = GPU** and **Internet = On**.

---

## Everyday commands

| What | Command |
|---|---|
| Run the quick tests | `pytest` |
| Open notebooks locally | `jupyter lab` (or open them in VS Code) |
| Run the training notebook on Kaggle (GPU) | `.\scripts\push_to_kaggle.ps1 train` |
| Run the export notebook on Kaggle (CPU) | `.\scripts\push_to_kaggle.ps1 export` |
| Copy the exported model into the app | `.\scripts\get_android_assets.ps1` |
| Download Kaggle outputs (models) | `kaggle kernels output talmagemadsen/optical-iff-classifier-train -p outputs/` |

---

## Dataset notes
- 10,000 images, 100 aircraft **variants** (we use the variant level, the hardest).
- Official splits: `train`, `val`, `trainval` (= train + val), and `test`.
  We train on `train` and check progress on `val`. `test` stays untouched until the
  very end, so the final score is honest.
- Every image has a ~20-pixel **copyright banner** along the bottom. `data.py` crops it off
  so the model can't use it as a shortcut.
- License: non-commercial research use only. That's fine for a class project, but it matters
  if the app is ever published.
