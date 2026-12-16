# get_android_assets.ps1: download the exported model and copy it into the Android app.
#
# Run this after 03_export.ipynb has finished on Kaggle (project root, .venv active):
#     .\scripts\get_android_assets.ps1
$ErrorActionPreference = 'Stop'

$download = 'outputs/export'
$assets = 'android/app/src/main/assets'

kaggle kernels output talmagemadsen/optical-iff-export -p $download
if ($LASTEXITCODE -ne 0) { throw 'Download failed. Has the export notebook finished?' }

# Copy only the files the app uses (the download also contains a log).
$files = 'classifier.tflite', 'labels.txt', 'iff_mapping.csv', 'model_spec.json',
         'test_image.png', 'test_expected.json'
New-Item -ItemType Directory -Force $assets | Out-Null
foreach ($f in $files) {
    Copy-Item "$download/android_assets/$f" $assets
    Write-Host "Copied $f"
}
