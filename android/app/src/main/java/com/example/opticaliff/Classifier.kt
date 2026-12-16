package com.example.opticaliff

import android.content.res.AssetManager
import android.graphics.Bitmap
import com.google.ai.edge.litert.Accelerator
import com.google.ai.edge.litert.CompiledModel
import org.json.JSONObject

/** One guess: a variant name and its probability (0..1). */
data class Guess(val label: String, val probability: Float)

/**
 * The variant classifier: image in, 100 probabilities out.
 *
 * It reads three files from app/src/main/assets/, all made by 03_export.ipynb:
 * classifier.tflite, labels.txt and model_spec.json.
 *
 * Creating it and calling it are both slow, so do it on a background thread.
 * Call close() when finished: the model's memory lives outside Kotlin's automatic cleanup.
 */
class Classifier(assets: AssetManager) : AutoCloseable {

    /** Variant names. Position in this list = position in the model's output. */
    val labels: List<String> = assets.readText("labels.txt").lines().filter { it.isNotBlank() }

    // Sizes come from the export, so switching models needs no code change.
    private val preprocessor = JSONObject(assets.readText("model_spec.json")).let {
        Preprocessor(resizeSize = it.getInt("resize_size"), imgSize = it.getInt("img_size"))
    }

    // CPU is the simplest, most predictable choice. We can try Accelerator.GPU later.
    // LiteRT only uses 1 thread unless told otherwise. Measured on a Pixel 5a (8 cores):
    // 1 thread 1440 ms, 2 threads 830 ms, 4 threads 780 ms, 6 threads 630 ms.
    private val model = CompiledModel.create(
        assets,
        "classifier.tflite",
        CompiledModel.Options(Accelerator.CPU).apply {
            cpuOptions = CompiledModel.CpuOptions(numThreads = 6)
        },
    )

    // Buffers are the memory the model reads from and writes to. We reuse them every time.
    private val inputs = model.createInputBuffers()
    private val outputs = model.createOutputBuffers()

    /** Returns one probability per label, in the same order as [labels]. */
    fun classify(bitmap: Bitmap): FloatArray {
        val pixels = IntArray(bitmap.width * bitmap.height)
        bitmap.getPixels(pixels, 0, bitmap.width, 0, 0, bitmap.width, bitmap.height)

        inputs[0].writeFloat(preprocessor.toModelInput(pixels, bitmap.width, bitmap.height))
        model.run(inputs, outputs)
        val probabilities = outputs[0].readFloat()

        check(probabilities.size == labels.size) {
            "The model has ${probabilities.size} outputs but labels.txt has ${labels.size} " +
                "lines. Are the asset files from different exports?"
        }
        return probabilities
    }

    /** The k most likely variants, best first. */
    fun top(probabilities: FloatArray, k: Int = 3): List<Guess> =
        probabilities.indices
            .sortedByDescending { probabilities[it] }
            .take(k)
            .map { Guess(labels[it], probabilities[it]) }

    override fun close() {
        inputs.forEach { it.close() }
        outputs.forEach { it.close() }
        model.close()
    }
}

/** Read a whole text file from the app's assets. */
fun AssetManager.readText(name: String): String =
    open(name).bufferedReader().use { it.readText() }
