package com.example.opticaliff

import android.content.Context
import android.graphics.Bitmap
import android.graphics.RectF
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.objectdetector.ObjectDetector

/** Where an aircraft is in the image (in pixels), and how sure the detector is. */
data class Found(val box: RectF, val score: Float)

/**
 * Finds aircraft with EfficientDet-Lite0, a ready-made model that knows 80 everyday object
 * types. We ignore all of them except "airplane". It can't tell variants apart: it only says
 * whether there is an aircraft, and where.
 */
class AircraftDetector(context: Context) : AutoCloseable {

    private val detector = ObjectDetector.createFromOptions(
        context,
        ObjectDetector.ObjectDetectorOptions.builder()
            .setBaseOptions(
                BaseOptions.builder().setModelAssetPath("efficientdet_lite0.tflite").build()
            )
            .setRunningMode(RunningMode.IMAGE)         // treat each frame as a separate photo
            .setCategoryAllowlist(listOf("airplane"))
            // Fairly low, because distant or hazy aircraft score low. Raise it if the app
            // "finds" aircraft that aren't there.
            .setScoreThreshold(0.3f)
            .build()
    )

    /** The most certain aircraft in the image, or null if there isn't one. */
    fun find(bitmap: Bitmap): Found? =
        detector.detect(BitmapImageBuilder(bitmap).build()).detections()
            .map { Found(it.boundingBox(), it.categories()[0].score()) }
            .maxByOrNull { it.score }

    override fun close() = detector.close()
}
