package com.example.opticaliff

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Color
import android.graphics.Matrix
import android.os.Bundle
import android.os.SystemClock
import android.util.Log
import android.util.Size
import android.view.ScaleGestureDetector
import android.widget.Button
import android.widget.TextView
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.core.resolutionselector.AspectRatioStrategy
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.lifecycle.awaitInstance
import androidx.camera.view.PreviewView
import androidx.lifecycle.lifecycleScope
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.Executors

private const val TAG = "OpticalIFF"

/**
 * The app's only screen. For each camera frame:
 *
 *   detector finds the aircraft -> crop around it -> classifier -> friend/foe -> screen
 *
 * Two threads matter here. The MAIN thread draws the screen and must never be kept waiting.
 * The WORKER thread runs the models, one frame at a time.
 */
class MainActivity : ComponentActivity() {

    private val worker = Executors.newSingleThreadExecutor()

    // Created, used and closed on the worker thread only.
    private var classifier: Classifier? = null
    private var detector: AircraftDetector? = null
    private lateinit var iff: IffDecider
    private val averager = FrameAverager()

    // Set by buttons on the main thread and read by the worker. @Volatile makes sure the
    // worker sees the change straight away.
    @Volatile private var useDetector = true
    @Volatile private var saveNextFrame = false

    private lateinit var preview: PreviewView
    private lateinit var overlay: BoxOverlay
    private lateinit var status: TextView
    private lateinit var details: TextView

    // Android shows the "allow camera?" question and calls this with the answer.
    private val askForCamera =
        registerForActivityResult(ActivityResultContracts.RequestPermission()) { allowed ->
            if (allowed) start() else status.text = "This app needs the camera"
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)
        preview = requireViewById(R.id.preview)
        overlay = requireViewById(R.id.overlay)
        status = requireViewById(R.id.status)
        details = requireViewById(R.id.details)
        // Show the whole camera image, with black bars if needed. BoxOverlay relies on this.
        preview.scaleType = PreviewView.ScaleType.FIT_CENTER

        requireViewById<Button>(R.id.save).setOnClickListener { saveNextFrame = true }
        requireViewById<Button>(R.id.detector).setOnClickListener {
            useDetector = !useDetector
            (it as Button).setText(if (useDetector) R.string.detector_on else R.string.detector_off)
        }

        if (checkSelfPermission(Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
            start()
        } else {
            askForCamera.launch(Manifest.permission.CAMERA)
        }
    }

    /** Load the models on the worker thread, then switch on the camera. */
    private fun start() {
        // A coroutine is a task that can pause without blocking its thread. This one pauses
        // while the worker loads the models, so the screen stays responsive.
        lifecycleScope.launch {
            try {
                val selfTest = withContext(worker.asCoroutineDispatcher()) {
                    val c = Classifier(assets).also { classifier = it }
                    detector = AircraftDetector(this@MainActivity)
                    iff = IffDecider(c.labels, parseIffCsv(assets.readText("iff_mapping.csv")))
                    runSelfTest(assets, c)
                }
                Log.i(TAG, selfTest)
                Toast.makeText(this@MainActivity, selfTest, Toast.LENGTH_LONG).show()
                startCamera()
            } catch (e: Exception) {
                Log.e(TAG, "Could not start", e)
                status.text = "Error"
                details.text = e.toString()
            }
        }
    }

    private suspend fun startCamera() {
        val cameraProvider = ProcessCameraProvider.awaitInstance(this)

        // Both streams use the same 4:3 shape, so the box lines up with the preview.
        val previewUseCase = Preview.Builder()
            .setResolutionSelector(
                ResolutionSelector.Builder()
                    .setAspectRatioStrategy(AspectRatioStrategy.RATIO_4_3_FALLBACK_AUTO_STRATEGY)
                    .build()
            )
            .build()
            .also { it.surfaceProvider = preview.surfaceProvider }

        val analysis = ImageAnalysis.Builder()
            .setResolutionSelector(
                ResolutionSelector.Builder()
                    .setAspectRatioStrategy(AspectRatioStrategy.RATIO_4_3_FALLBACK_AUTO_STRATEGY)
                    // Large, because a distant aircraft only fills a small part of the frame.
                    .setResolutionStrategy(
                        ResolutionStrategy(
                            Size(1920, 1440),
                            ResolutionStrategy.FALLBACK_RULE_CLOSEST_LOWER_THEN_HIGHER,
                        )
                    )
                    .build()
            )
            .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
            // If the models are slower than the camera, skip frames instead of falling behind.
            .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
            .build()
        // `use` closes the frame afterwards. Until we do, the camera won't send another one.
        analysis.setAnalyzer(worker) { frame -> frame.use { analyse(it) } }

        cameraProvider.unbindAll()
        // Tied to this screen's lifecycle: the camera stops by itself when the app is hidden.
        val camera = cameraProvider.bindToLifecycle(
            this, CameraSelector.DEFAULT_BACK_CAMERA, previewUseCase, analysis
        )

        // Pinch to zoom. The zoom applies to the frames we classify too, not just the preview.
        val pinch = ScaleGestureDetector(
            this,
            object : ScaleGestureDetector.SimpleOnScaleGestureListener() {
                override fun onScale(g: ScaleGestureDetector): Boolean {
                    val zoom = camera.cameraInfo.zoomState.value ?: return false
                    camera.cameraControl.setZoomRatio(
                        (zoom.zoomRatio * g.scaleFactor).coerceIn(zoom.minZoomRatio, zoom.maxZoomRatio)
                    )
                    return true
                }
            },
        )
        overlay.setOnTouchListener { view, event ->
            pinch.onTouchEvent(event)
            if (event.actionMasked == android.view.MotionEvent.ACTION_UP) view.performClick()
            true
        }
    }

    /** Process one frame. Runs on the worker thread. */
    private fun analyse(frame: ImageProxy) {
        val classifier = classifier ?: return
        val detector = detector ?: return
        try {
            val started = SystemClock.elapsedRealtime()
            val image = frame.toBitmap().rotated(frame.imageInfo.rotationDegrees)

            // 1. Where is the aircraft?
            val detecting = useDetector
            val found = if (detecting) detector.find(image) else null
            val crop = when {
                found != null -> found.box.let {
                    cropAround(it.left, it.top, it.right, it.bottom, image.width, image.height)
                }
                detecting -> null // looked, but found nothing
                else -> centreCrop(image.width, image.height)
            }
            val detected = SystemClock.elapsedRealtime()

            if (crop == null) {
                averager.reset()
                val readout = Readout(
                    "NO AIRCRAFT",
                    "Pinch to zoom in, or turn the detector off.\n${detected - started} ms",
                    Color.LTGRAY, box = null,
                )
                if (saveNextFrame) save(image, null, readout, top = "")
                show(readout, image)
                return
            }

            // 2. Which variant, and friend or foe?
            val cropped = Bitmap.createBitmap(image, crop.left, crop.top, crop.width, crop.height)
            val thisFrame = classifier.classify(cropped)
            val probabilities = averager.add(thisFrame)
            val call = iff.decide(probabilities)
            val top = classifier.top(probabilities)
            val finished = SystemClock.elapsedRealtime()

            // 3. Show it, and save it if the button was pressed.
            val color = when (call.group) {
                "friend" -> Color.GREEN
                "foe" -> Color.RED
                AMBIGUOUS -> Color.YELLOW
                else -> Color.CYAN
            }
            val details = buildString {
                top.forEach { appendLine("%s  %.0f%%".format(it.label, it.probability * 100)) }
                if (found != null) append("Aircraft %.0f%% sure. ".format(found.score * 100))
                append("Find ${detected - started} ms, identify ${finished - detected} ms")
            }
            val readout = Readout(
                "%s  %.0f%%".format(call.text, call.confidence * 100), details, color, crop
            )
            if (saveNextFrame) {
                // For the CSV: what the model said about THIS photo, not the average of several.
                val thisTop = classifier.top(thisFrame)
                    .joinToString(" | ") { "${it.label} %.2f".format(it.probability) }
                save(image, cropped, readout, thisTop)
            }
            show(readout, image)
        } catch (e: Exception) {
            Log.e(TAG, "Frame failed", e)
            runOnUiThread { details.text = "Error: $e" }
        }
    }

    /** Put a readout on the screen. Only the main thread may touch the screen. */
    private fun show(readout: Readout, image: Bitmap) = runOnUiThread {
        status.text = readout.title
        status.setTextColor(readout.color)
        details.text = readout.details
        overlay.show(readout.box, image.width, image.height, readout.color)
    }

    /**
     * Save this frame twice:
     *  - to the gallery: the photo with the box and the readout drawn on it, for looking at
     *  - to the app's own folder: the clean photo, the exact crop the classifier saw, and a
     *    line in captures.csv. These are for debugging, and as a real-world test set later.
     */
    private fun save(image: Bitmap, crop: Bitmap?, readout: Readout, top: String) {
        saveNextFrame = false
        val folder = File(getExternalFilesDir(null), "captures").apply { mkdirs() }
        val name = SimpleDateFormat("yyyyMMdd_HHmmss_SSS", Locale.US).format(Date())
        image.writeJpeg(File(folder, "${name}_full.jpg"))
        crop?.writeJpeg(File(folder, "${name}_crop.jpg"))
        File(folder, "captures.csv").appendText("$name,${readout.title},$top\n")

        saveToGallery(this, drawReadout(image, readout), name)
        runOnUiThread { Toast.makeText(this, "Saved to gallery", Toast.LENGTH_SHORT).show() }
    }

    override fun onDestroy() {
        super.onDestroy()
        // Close the models on the worker, so it happens after any frame still in progress.
        worker.execute {
            classifier?.close()
            detector?.close()
            classifier = null
            detector = null
        }
        worker.shutdown()
    }
}

/** Camera sensors are mounted sideways, so frames must be turned upright. */
private fun Bitmap.rotated(degrees: Int): Bitmap {
    if (degrees == 0) return this
    val turn = Matrix().apply { postRotate(degrees.toFloat()) }
    return Bitmap.createBitmap(this, 0, 0, width, height, turn, true)
}

private fun Bitmap.writeJpeg(file: File) {
    file.outputStream().use { compress(Bitmap.CompressFormat.JPEG, 95, it) }
}
