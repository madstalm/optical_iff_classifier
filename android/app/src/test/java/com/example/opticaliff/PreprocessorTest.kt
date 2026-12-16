package com.example.opticaliff

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs

/** Runs on the laptop: right-click this file in Android Studio -> Run. */
class PreprocessorTest {

    /**
     * pillow_resize.txt holds random images and Pillow's own resized versions, three lines
     * per case: "width height outWidth outHeight", input RGB values, expected RGB values.
     * One case shrinks and one enlarges.
     */
    @Test
    fun resizeMatchesPillow() {
        val lines = javaClass.getResource("/pillow_resize.txt")!!.readText().trim().lines()
        for (case in lines.chunked(3)) {
            val (header, input, expected) = case.map { line ->
                line.trim().split(" ").map { it.toInt() }.toIntArray()
            }
            val actual = resizeLikePillow(input, header[0], header[1], header[2], header[3])

            assertEquals(expected.size, actual.size)
            val maxDiff = actual.indices.maxOf { abs(actual[it] - expected[it]) }
            assertTrue("Off by $maxDiff brightness levels", maxDiff <= 1)
        }
    }

    @Test
    fun cropsTheCentreAndKeepsRgbOrder() {
        // A 4x4 image where red = column, green = row, blue = 7. With resizeSize = 4 the
        // resize changes nothing, so we should get exactly the middle 2x2 pixels back.
        val argb = IntArray(16) { i -> (0xFF shl 24) or ((i % 4) shl 16) or ((i / 4) shl 8) or 7 }
        val expected = floatArrayOf(
            1f, 1f, 7f,   2f, 1f, 7f,
            1f, 2f, 7f,   2f, 2f, 7f,
        )
        assertArrayEquals(expected, Preprocessor(4, 2).toModelInput(argb, 4, 4), 0f)
    }
}
