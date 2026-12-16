# Android app

Where it stands: the app classifies one bundled test image and checks that the phone gives
the same answer as the laptop. No camera, friend/foe logic or aircraft detector yet.

## First-time setup
1. Install [Android Studio](https://developer.android.com/studio) (Rabbit 2, 2026.2.2, or
   newer) with the default options. It includes the Android SDK.
2. In Android Studio, choose **Open** and pick this `android/` folder (not the repo root).
   The first "Gradle sync" downloads the build tools and libraries.
3. On the phone: Settings → About phone → tap **Build number** 7 times, then turn on
   **USB debugging** in Developer options. Plug it in and accept the prompt.
4. Press the green **Run** button. Without a model you'll see a hello message.

## Adding the model
1. In `notebooks/export/kernel-metadata.json`, set the training version to export (the number
   at the end of `kernel_sources`). Then run the export notebook: `.\scripts\push_to_kaggle.ps1 export`
2. When it finishes: `.\scripts\get_android_assets.ps1`
3. Press **Run** again. The screen should say **PASS**.

The files in `app/src/main/assets/` are not in git: the model is large, and the test photo
comes from the dataset, which we shouldn't republish.

## The code (`app/src/main/java/com/example/opticaliff/`)
| File | What it does |
|---|---|
| `MainActivity.kt` | The screen. Runs the self-test and shows the result. |
| `Classifier.kt` | Loads the model and labels, turns an image into probabilities. |
| `Preprocessor.kt` | Resizes and crops exactly as training did. Twin of `preprocess_for_app` in `src/aircraft/export.py`. |
