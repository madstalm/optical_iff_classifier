package com.example.opticaliff

import android.content.ContentValues
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.provider.MediaStore

/** Everything the screen shows for one frame, so the same readout can be drawn on a photo. */
data class Readout(val title: String, val details: String, val color: Int, val box: CropBox?)

/**
 * Make a picture of the readout: the photo with the box on it, and the text in a black strip
 * underneath (so it never covers the aircraft). It draws on a copy, so the photo is unchanged.
 */
fun drawReadout(photo: Bitmap, readout: Readout): Bitmap {
    // Sizes relative to the photo, so it looks the same at any resolution.
    val unit = photo.width / 30f
    val lines = readout.details.trim().lines()
    val stripHeight = (unit * (3.2f + 1.6f * lines.size)).toInt()

    val result = Bitmap.createBitmap(photo.width, photo.height + stripHeight, Bitmap.Config.ARGB_8888)
    val canvas = Canvas(result)
    canvas.drawColor(Color.BLACK)
    canvas.drawBitmap(photo, 0f, 0f, null)

    val paint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = readout.color }
    readout.box?.let {
        paint.style = Paint.Style.STROKE
        paint.strokeWidth = unit / 6
        canvas.drawRect(
            it.left.toFloat(), it.top.toFloat(),
            (it.left + it.width).toFloat(), (it.top + it.height).toFloat(), paint,
        )
    }

    // drawText's y is the BASELINE (the line letters sit on), not the top of the text.
    paint.style = Paint.Style.FILL
    paint.textSize = unit * 2
    paint.isFakeBoldText = true
    var y = photo.height + unit * 2.2f
    canvas.drawText(readout.title, unit, y, paint)

    paint.color = Color.WHITE
    paint.textSize = unit * 1.2f
    paint.isFakeBoldText = false
    for (line in lines) {
        y += unit * 1.6f
        canvas.drawText(line, unit, y, paint)
    }
    return result
}

/**
 * Add a picture to the phone's gallery, in the album "OpticalIFF". MediaStore is Android's
 * shared photo library. Apps may add their own pictures to it without asking permission.
 */
fun saveToGallery(context: Context, picture: Bitmap, name: String) {
    val info = ContentValues().apply {
        put(MediaStore.Images.Media.DISPLAY_NAME, "$name.jpg")
        put(MediaStore.Images.Media.MIME_TYPE, "image/jpeg")
        put(MediaStore.Images.Media.RELATIVE_PATH, "Pictures/OpticalIFF")
    }
    val resolver = context.contentResolver
    val uri = resolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, info)
        ?: error("The gallery refused the picture")
    resolver.openOutputStream(uri)?.use { picture.compress(Bitmap.CompressFormat.JPEG, 92, it) }
        ?: error("Could not write to the gallery")
}
