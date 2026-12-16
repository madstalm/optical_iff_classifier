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

# The export contains the friend/foe table from when it ran. Use the current one instead.
Copy-Item 'src/aircraft/iff_mapping.csv' $assets

# The aircraft detector is a ready-made model from Google. It only needs downloading once.
$detector = "$assets/efficientdet_lite0.tflite"
if (-not (Test-Path $detector)) {
    Invoke-WebRequest -UseBasicParsing -OutFile $detector `
        'https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite0/float32/latest/efficientdet_lite0.tflite'
    Write-Host 'Downloaded the aircraft detector'
}
