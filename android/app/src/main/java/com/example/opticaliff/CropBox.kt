package com.example.opticaliff

import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/** A rectangle in image pixels. Our own class (not Android's Rect), so laptop tests work. */
data class CropBox(val left: Int, val top: Int, val width: Int, val height: Int)

/** The training photos are about 3:2 (width:height), with the aircraft filling most of them. */
private const val ASPECT = 1.5f

/**
 * Choose what to show the classifier: the detected aircraft plus some margin.
 *
 * We crop to the SHAPE of the training photos (3:2), not to a square. The preprocessing
 * squashes every image into a square, so the model learned what aircraft look like after a
 * 3:2 photo is squashed. A square crop wouldn't be squashed, and the aircraft would look
 * longer than the model expects.
 *
 * The margin matters because preprocessing also trims about 6% off every edge.
 */
fun cropAround(
    left: Float, top: Float, right: Float, bottom: Float,
    imageWidth: Int, imageHeight: Int, margin: Float = 0.15f,
): CropBox {
    var width = (right - left) * (1 + 2 * margin)
    var height = (bottom - top) * (1 + 2 * margin)
    // Grow the short side until the shape is 3:2.
    if (width / height < ASPECT) width = height * ASPECT else height = width / ASPECT
    // It can't be bigger than the image...
    width = min(width, imageWidth.toFloat())
    height = min(height, imageHeight.toFloat())
    // ...or stick out of it, so slide it back inside.
    val x = max(0f, min((left + right - width) / 2, imageWidth - width))
    val y = max(0f, min((top + bottom - height) / 2, imageHeight - height))

    val l = x.toInt()
    val t = y.toInt()
    return CropBox(
        l, t,
        width.roundToInt().coerceIn(1, imageWidth - l),
        height.roundToInt().coerceIn(1, imageHeight - t),
    )
}

/** The biggest 3:2 crop in the middle of the image. Used when the detector is off. */
fun centreCrop(imageWidth: Int, imageHeight: Int): CropBox {
    val width = min(imageWidth.toFloat(), imageHeight * ASPECT)
    val height = width / ASPECT
    return CropBox(
        ((imageWidth - width) / 2).toInt(), ((imageHeight - height) / 2).toInt(),
        width.toInt(), height.toInt(),
    )
}
