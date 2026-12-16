package com.example.opticaliff

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.util.AttributeSet
import android.view.View
import kotlin.math.min

/** A see-through layer over the camera preview that outlines what the classifier looks at. */
class BoxOverlay(context: Context, attrs: AttributeSet?) : View(context, attrs) {

    private val paint = Paint().apply {
        style = Paint.Style.STROKE
        strokeWidth = 6f
    }
    private var box: CropBox? = null
    private var imageWidth = 1
    private var imageHeight = 1

    /** Show a box given in image pixels, or hide it with null. */
    fun show(box: CropBox?, imageWidth: Int, imageHeight: Int, color: Int = Color.WHITE) {
        this.box = box
        this.imageWidth = imageWidth
        this.imageHeight = imageHeight
        paint.color = color
        invalidate() // ask Android to call onDraw again
    }

    override fun onDraw(canvas: Canvas) {
        val b = box ?: return
        // The preview is scaled to fit the screen and centred, leaving black bars. Do the
        // same maths here, to turn image pixels into screen pixels.
        val scale = min(width / imageWidth.toFloat(), height / imageHeight.toFloat())
        val dx = (width - imageWidth * scale) / 2
        val dy = (height - imageHeight * scale) / 2
        canvas.drawRect(
            dx + b.left * scale, dy + b.top * scale,
            dx + (b.left + b.width) * scale, dy + (b.top + b.height) * scale, paint,
        )
    }
}
