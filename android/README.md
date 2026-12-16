# Android app

For each camera frame: find the aircraft, crop around it, identify the variant, then make a
friend/foe call. Everything runs on the phone, with no internet needed.

## First-time setup
1. Install [Android Studio](https://developer.android.com/studio) (Rabbit 2, 2026.2.2, or
   newer) with the default options. It includes the Android SDK.
2. In Android Studio, choose **Open** and pick this `android/` folder (not the repo root).
   The first "Gradle sync" downloads the build tools and libraries.
3. On the phone: Settings → About phone → tap **Build number** 7 times, then turn on
   **USB debugging** in Developer options. Plug it in and accept the prompt.
4. Add the model files (next section), then press the green **Run** button.

## Adding the model
1. In `notebooks/export/kernel-metadata.json`, set the training version to export (the number
   at the end of `kernel_sources`). Then run the export notebook: `.\scripts\push_to_kaggle.ps1 export`
2. When it finishes: `.\scripts\get_android_assets.ps1`
3. Press **Run**. A message at startup should say **Self-test PASS**, which means the phone
   gives the same answer as the laptop.

The script also copies `src/aircraft/iff_mapping.csv` and downloads the aircraft detector.

## Using it
- **Pinch** to zoom in until the aircraft fills a good part of the screen.
- **Detector: OFF** identifies whatever is in the middle box, for aircraft the detector misses.
- **Save photo** adds a picture with the box and readout to the gallery (album OpticalIFF). It
  also keeps the clean photo, the crop the model saw and the answer. Copy those to
  `outputs/captures` with the phone plugged in (uninstalling the app deletes them):
  ```powershell
  & "$env:LOCALAPPDATA\Android\Sdk\platform-tools\adb.exe" pull /sdcard/Android/data/com.example.opticaliff/files/captures outputs/
  ```

The files in `app/src/main/assets/` are not in git: the model is large, and the test photo
comes from the dataset, which we shouldn't republish.

## The code (`app/src/main/java/com/example/opticaliff/`)
| File | What it does |
|---|---|
| `MainActivity.kt` | The screen, the camera, and the steps for each frame. |
| `AircraftDetector.kt` | Finds the aircraft (MediaPipe EfficientDet-Lite0). |
| `CropBox.kt` | Chooses the 3:2 crop around the aircraft. |
| `Classifier.kt` | Loads the model and labels, turns an image into probabilities. |
| `Preprocessor.kt` | Resizes and crops exactly as training did. Twin of `preprocess_for_app` in `src/aircraft/export.py`. |
| `FrameAverager.kt` | Averages the last 3 frames for steadier answers. |
| `IffDecider.kt` | Friend/foe call. Twin of `iff_decisions` in `src/aircraft/evaluate.py`. |
| `BoxOverlay.kt` | Draws the box over the preview. |
| `Readout.kt` | Draws the readout on a photo and saves it to the gallery. |
| `SelfTest.kt` | Compares the phone with the laptop at startup. |
