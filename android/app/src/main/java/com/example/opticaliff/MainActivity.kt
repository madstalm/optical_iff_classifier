package com.example.opticaliff

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.os.Bundle
import android.util.Log
import android.widget.ImageView
import android.widget.TextView
import androidx.activity.ComponentActivity
import androidx.lifecycle.lifecycleScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.json.JSONObject
import kotlin.math.abs
import kotlin.system.measureTimeMillis

/**
 * The app's only screen (an "Activity"). For now it classifies one bundled test image and
 * checks the answer against the laptop's. The camera comes later.
 *
 * Before the model files exist, it just says so. That makes it a working "hello world".
 */
class MainActivity : ComponentActivity() {

    // Android calls this when the screen is created.
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)
        val imageView = requireViewById<ImageView>(R.id.image)
        val resultView = requireViewById<TextView>(R.id.result)

        if ("classifier.tflite" !in assets.list("").orEmpty()) {
            resultView.text = "Hello! The app works.\n\nNo model yet. Run 03_export.ipynb on " +
                "Kaggle, then scripts/get_android_assets.ps1, and reinstall the app."
            return
        }

        // The main thread draws the screen. If it's busy, the app freezes. So we start a
        // coroutine (a task that can pause) and move the slow part to a background thread.
        lifecycleScope.launch {
            try {
                val bitmap = assets.open("test_image.png").use { BitmapFactory.decodeStream(it) }
                imageView.setImageBitmap(bitmap)
                resultView.text = withContext(Dispatchers.Default) { runSelfTest(bitmap) }
            } catch (e: Exception) {
                // Show the problem on screen, and the full details in Logcat.
                Log.e("OpticalIFF", "Self-test failed to run", e)
                resultView.text = "Error: ${e.message}"
            }
        }
    }

    /** Classify the test image and compare with the probabilities computed on export. */
    private fun runSelfTest(bitmap: Bitmap): String {
        val json = JSONObject(assets.readText("test_expected.json")).getJSONArray("probabilities")
        val expected = FloatArray(json.length()) { json.getDouble(it).toFloat() }

        // `use` calls close() for us at the end, even if something goes wrong.
        Classifier(assets).use { classifier ->
            var actual = FloatArray(0)
            val firstMs = measureTimeMillis { actual = classifier.classify(bitmap) }
            // The first run includes one-time setup, so time a second one as well.
            val secondMs = measureTimeMillis { classifier.classify(bitmap) }

            check(actual.size == expected.size) { "test_expected.json is from another export" }
            val maxDiff = actual.indices.maxOf { abs(actual[it] - expected[it]) }
            val sameWinner = classifier.top(actual, 1)[0].label == classifier.top(expected, 1)[0].label
            // Looser than the 0.001 used in Python: our resize may be off by 1 brightness
            // level (out of 255), and phone chips round slightly differently.
            val passed = sameWinner && maxDiff < 0.01f

            return buildString {
                appendLine(if (passed) "PASS: matches the laptop" else "FAIL: differs from the laptop")
                appendLine("Largest difference: %.5f".format(maxDiff))
                appendLine("Time: $firstMs ms first, then $secondMs ms")
                appendLine()
                appendLine("Phone:")
                classifier.top(actual).forEach { appendLine("  ${it.label}  %.1f%%".format(it.probability * 100)) }
                appendLine("Laptop:")
                classifier.top(expected).forEach { appendLine("  ${it.label}  %.1f%%".format(it.probability * 100)) }
            }
        }
    }
}
