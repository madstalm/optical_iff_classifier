package com.example.opticaliff

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class IffAndCropTest {
    private val labels = listOf("C-47", "DC-3", "F-16", "A320")
    private val csv = "variant,family,manufacturer,iff\nC-47,DC-3,Douglas,friend\r\n" +
        "DC-3,DC-3,Douglas,neutral\nF-16,F-16,GD,friend\nA320,A320,Airbus,neutral\n"

    /** The same numbers as tests/test_evaluate.py, so Python and Kotlin must agree. */
    @Test
    fun sumsGroupsAndFlagsSplitDecisions() {
        val iff = IffDecider(labels, parseIffCsv(csv))
        // neutral = 0.45 + 0.10 = 0.55: not sure (Python says ambiguous), but leaning.
        assertEquals("LIKELY NEUTRAL", iff.decide(floatArrayOf(0.40f, 0.45f, 0.05f, 0.10f)).text)
        // With no group reaching 0.5, it's ambiguous.
        val partly = IffDecider(labels, mapOf("C-47" to "friend", "DC-3" to "neutral"))
        assertEquals("AMBIGUOUS", partly.decide(floatArrayOf(0.40f, 0.45f, 0.05f, 0.10f)).text)
        val sure = iff.decide(floatArrayOf(0.02f, 0.03f, 0.90f, 0.05f))
        assertEquals("friend", sure.group)
        assertEquals(0.92f, sure.confidence, 1e-5f)
    }

    @Test
    fun averagesOnlyTheLastFrames() {
        val avg = FrameAverager(frames = 2)
        avg.add(floatArrayOf(1f, 0f))
        assertEquals(0.5f, avg.add(floatArrayOf(0f, 1f))[0], 1e-6f)
        assertEquals(0f, avg.add(floatArrayOf(0f, 1f))[0], 1e-6f)   // the first one dropped out
        avg.reset()
        assertEquals(1f, avg.add(floatArrayOf(1f, 0f))[0], 1e-6f)
    }

    @Test
    fun cropIsThreeByTwoAndContainsTheAircraft() {
        val c = cropAround(500f, 600f, 900f, 700f, 1440, 1920)
        assertEquals(1.5f, c.width / c.height.toFloat(), 0.01f)
        assertTrue(c.left <= 500 && c.left + c.width >= 900 && c.top <= 600 && c.top + c.height >= 700)
    }

    @Test
    fun cropNeverLeavesTheImage() {
        val boxes = listOf(
            listOf(-20f, -20f, 60f, 40f), listOf(1400f, 1900f, 1445f, 1925f),
            listOf(0f, 0f, 1440f, 1920f), listOf(700f, 10f, 720f, 1900f),
        )
        val crops = boxes.map { cropAround(it[0], it[1], it[2], it[3], 1440, 1920) } +
            centreCrop(1440, 1920) + centreCrop(1920, 1440)
        crops.forEachIndexed { i, c ->
            val (w, h) = if (i == crops.lastIndex) 1920 to 1440 else 1440 to 1920
            assertTrue("$c", c.left >= 0 && c.top >= 0 && c.left + c.width <= w && c.top + c.height <= h)
        }
    }
}
