# push_to_kaggle.ps1: upload a notebook to Kaggle. Kaggle STARTS RUNNING IT IMMEDIATELY.
#
# Usage (from the project root, with the .venv active):
#     .\scripts\push_to_kaggle.ps1 train      # 02_train.ipynb   (uses GPU quota)
#     .\scripts\push_to_kaggle.ps1 export     # 03_export.ipynb  (CPU only)
#
# If PowerShell says running scripts is disabled, allow it for this window only:
#     Set-ExecutionPolicy -Scope Process Bypass
param(
    [Parameter(Mandatory)]
    [ValidateSet('train', 'export')]
    [string]$Notebook
)

# Kaggle installs our code FROM GITHUB, so stop if GitHub doesn't have the latest version.
if (git status --porcelain) {
    Write-Error "You have uncommitted changes, and Kaggle won't see them. Commit and push first."
    exit 1
}
git fetch --quiet origin
if ((git rev-parse HEAD) -ne (git rev-parse '@{u}')) {
    Write-Error "Your commits differ from GitHub. Run 'git push' (or 'git pull') first."
    exit 1
}

# Each folder holds one notebook plus the kernel-metadata.json that describes it.
$folder = if ($Notebook -eq 'train') { 'notebooks' } else { 'notebooks/export' }
kaggle kernels push -p $folder
