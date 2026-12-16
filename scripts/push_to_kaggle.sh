#!/usr/bin/env bash
# push_to_kaggle.sh: upload notebooks/02_train.ipynb to Kaggle.
#
# Usage (from the project root):   bash scripts/push_to_kaggle.sh
#
# What it does:
#   1. Warns you if you have code changes that aren't pushed to GitHub yet,
#      because the Kaggle notebook installs the code FROM GitHub.
#   2. Uploads the notebook described in notebooks/kernel-metadata.json.
#      Kaggle then starts a run, which you can watch on kaggle.com.
#
# Needs: the Kaggle CLI (pip install kaggle) and your API token set up
# (see README, "One-time setup -> Kaggle").

set -euo pipefail   # stop on the first error, undefined variable, or failed pipe

# --- 1. Is everything committed and pushed? ---
if [ -n "$(git status --porcelain)" ]; then
  echo "WARNING: you have uncommitted changes. Kaggle won't see them."
fi
git fetch --quiet origin || true
if [ "$(git rev-parse HEAD)" != "$(git rev-parse '@{u}' 2>/dev/null || echo none)" ]; then
  echo "WARNING: your local commits differ from GitHub. Run 'git push' first."
fi

# --- 2. Upload the notebook ---
kaggle kernels push -p notebooks
echo "Done. Open the notebook on kaggle.com to watch the run."
