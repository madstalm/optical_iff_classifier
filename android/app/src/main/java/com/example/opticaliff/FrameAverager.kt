package com.example.opticaliff

/**
 * Averages the classifier's answers over the last few frames.
 *
 * One frame can be blurry or badly cropped and give an odd answer. Averaging several looks
 * at the same aircraft evens that out. The price is a short lag when you move to another
 * aircraft, so call [reset] whenever the aircraft leaves the picture.
 */
class FrameAverager(private val frames: Int = 3) {
    private val recent = ArrayDeque<FloatArray>()

    fun add(probabilities: FloatArray): FloatArray {
        recent.addLast(probabilities)
        if (recent.size > frames) recent.removeFirst()
        return FloatArray(probabilities.size) { i ->
            recent.sumOf { it[i].toDouble() }.toFloat() / recent.size
        }
    }

    fun reset() = recent.clear()
}
