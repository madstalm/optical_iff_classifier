// Build settings for the app itself.
plugins {
    id("com.android.application")
}

android {
    namespace = "com.example.opticaliff"
    compileSdk = 36              // Android version we compile against

    defaultConfig {
        applicationId = "com.example.opticaliff"
        minSdk = 28              // oldest Android we support (9)
        targetSdk = 36           // newest Android we've designed for
        versionCode = 1
        versionName = "0.1"
    }

    // Keep the model uncompressed inside the app, so LiteRT can read it directly.
    androidResources {
        noCompress += "tflite"
    }
}

dependencies {
    // LiteRT: runs the .tflite model.
    implementation("com.google.ai.edge.litert:litert:2.4.2")
    // ComponentActivity: the base class for our screen.
    implementation("androidx.activity:activity-ktx:1.13.0")
    // lifecycleScope + coroutines: do slow work without freezing the screen.
    implementation("androidx.lifecycle:lifecycle-runtime-ktx:2.10.0")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.9.0")

    // Tests that run on the laptop, with no phone needed.
    testImplementation("junit:junit:4.13.2")
}
