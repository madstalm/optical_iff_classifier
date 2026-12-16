package com.example.opticaliff

import android.content.res.AssetManager
import android.graphics.BitmapFactory
import org.json.JSONObject
import kotlin.math.abs

/**
 * Classify the bundled test image and compare with the probabilities computed on export.
 * If this says FAIL, the phone and laptop disagree, so don't trust the live results.
 */
fun runSelfTest(assets: AssetManager, classifier: Classifier): String {
    val bitmap = assets.open("test_image.png").use { BitmapFactory.decodeStream(it) }
    val json = JSONObject(assets.readText("test_expected.json")).getJSONArray("probabilities")
    val expected = FloatArray(json.length()) { json.getDouble(it).toFloat() }
    val actual = classifier.classify(bitmap)

    check(actual.size == expected.size) { "test_expected.json is from another export" }
    val maxDiff = actual.indices.maxOf { abs(actual[it] - expected[it]) }
    val phone = classifier.top(actual, 1)[0]
    val laptop = classifier.top(expected, 1)[0]
    // Looser than the 0.001 used in Python: our resize may be off by 1 brightness level
    // (out of 255), and phone chips round slightly differently.
    val passed = phone.label == laptop.label && maxDiff < 0.01f
    return "Self-test %s: phone %s, laptop %s, largest difference %.5f"
        .format(if (passed) "PASS" else "FAIL", phone.label, laptop.label, maxDiff)
}
