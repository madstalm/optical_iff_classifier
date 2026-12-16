package com.example.opticaliff

import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

/**
 * Turns an image into the numbers the model expects. This is the Kotlin twin of
 * `preprocess_for_app` in src/aircraft/export.py: if you change one, change the other.
 *
 *   1. squash the whole image to resizeSize x resizeSize
 *   2. cut imgSize x imgSize out of the centre
 *   3. list the pixels as R, G, B, R, G, B, ... with values 0..255
 *
 * Why not use Android's Bitmap.createScaledBitmap? When shrinking a photo, it only looks
 * at a few pixels around each point and skips the rest. Pillow (used in training)
 * averages ALL the pixels it shrinks away. The results look alike to us, but differ
 * enough to shift the model's predictions, so we redo Pillow's method here.
 *
 * Nothing here uses Android classes, so it can be tested on the laptop (PreprocessorTest).
 */
class Preprocessor(private val resizeSize: Int, private val imgSize: Int) {

    /** @param argb one Int per pixel, row by row, as Bitmap.getPixels() returns them. */
    fun toModelInput(argb: IntArray, width: Int, height: Int): FloatArray {
        val resized = resizeLikePillow(argbToRgb(argb), width, height, resizeSize, resizeSize)

        val offset = (resizeSize - imgSize) / 2
        val input = FloatArray(imgSize * imgSize * 3)
        var i = 0
        for (y in 0 until imgSize) {
            for (x in 0 until imgSize) {
                val start = ((y + offset) * resizeSize + (x + offset)) * 3
                for (channel in 0 until 3) input[i++] = resized[start + channel].toFloat()
            }
        }
        return input
    }
}

/**
 * Android packs each pixel into one Int: 8 bits each of alpha, red, green and blue.
 * `shr` shifts the bits we want to the right end, and `and 0xFF` keeps only those 8.
 */
fun argbToRgb(argb: IntArray): IntArray {
    val rgb = IntArray(argb.size * 3)
    for (i in argb.indices) {
        rgb[i * 3] = (argb[i] shr 16) and 0xFF
        rgb[i * 3 + 1] = (argb[i] shr 8) and 0xFF
        rgb[i * 3 + 2] = argb[i] and 0xFF
    }
    return rgb
}

/** For one output pixel: the first input pixel it uses, and the weight of each one. */
private class Weights(val start: Int, val values: DoubleArray)

/**
 * Work out how to mix input pixels into each output pixel, along one direction.
 * The weights form a triangle: pixels near the centre count most, fading to zero.
 * The more we shrink, the wider the triangle, so no pixel is skipped.
 */
private fun triangleWeights(inSize: Int, outSize: Int): List<Weights> {
    val scale = inSize.toDouble() / outSize
    val radius = max(scale, 1.0)
    return List(outSize) { i ->
        val center = (i + 0.5) * scale
        val start = max((center - radius + 0.5).toInt(), 0)
        val end = min((center + radius + 0.5).toInt(), inSize)
        val raw = DoubleArray(end - start) { k ->
            max(0.0, 1.0 - abs((start + k + 0.5 - center) / radius))
        }
        val total = raw.sum()
        Weights(start, DoubleArray(raw.size) { raw[it] / total }) // weights add up to 1
    }
}

/**
 * Resize an RGB image the way Pillow's BILINEAR filter does (within 1 brightness level).
 * It resizes the width first and then the height. Two simple passes give the same
 * result as one 2-D pass, with far less work.
 */
fun resizeLikePillow(rgb: IntArray, width: Int, height: Int, outWidth: Int, outHeight: Int): IntArray {
    // Pass 1: width -> outWidth
    val columns = triangleWeights(width, outWidth)
    val narrow = IntArray(outWidth * height * 3)
    for (y in 0 until height) {
        for (x in 0 until outWidth) {
            val w = columns[x]
            for (channel in 0 until 3) {
                var sum = 0.0
                for (k in w.values.indices) {
                    sum += rgb[(y * width + w.start + k) * 3 + channel] * w.values[k]
                }
                narrow[(y * outWidth + x) * 3 + channel] = (sum + 0.5).toInt() // round
            }
        }
    }

    // Pass 2: height -> outHeight
    val rows = triangleWeights(height, outHeight)
    val out = IntArray(outWidth * outHeight * 3)
    for (y in 0 until outHeight) {
        val w = rows[y]
        for (x in 0 until outWidth) {
            for (channel in 0 until 3) {
                var sum = 0.0
                for (k in w.values.indices) {
                    sum += narrow[((w.start + k) * outWidth + x) * 3 + channel] * w.values[k]
                }
                out[(y * outWidth + x) * 3 + channel] = (sum + 0.5).toInt()
            }
        }
    }
    return out
}
