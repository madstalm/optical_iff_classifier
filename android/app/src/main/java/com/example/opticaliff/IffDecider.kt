package com.example.opticaliff

/**
 * The friend/foe answer.
 * @param group       "friend", "foe", ... or AMBIGUOUS
 * @param confidence  the best group's total probability
 * @param likely      true if we lean towards this group without being sure
 */
data class IffCall(val group: String, val confidence: Float, val likely: Boolean = false) {
    /** For the screen, e.g. "FOE", "LIKELY FOE" or "AMBIGUOUS". */
    val text get() = (if (likely) "likely $group" else group).uppercase()
}

const val AMBIGUOUS = "ambiguous"

/**
 * Turns variant probabilities into a friend/foe call. Kotlin twin of `iff_decisions` in
 * src/aircraft/evaluate.py.
 *
 * It adds up the probabilities of all variants in each group. Being torn between two
 * friendly look-alikes is still a confident "friend". The best group's total decides:
 *   [sureAt] or more     -> "friend"
 *   [likelyAt] or more   -> "likely friend"
 *   less                 -> "ambiguous"
 * (Python has no "likely" level: it calls everything below its one threshold ambiguous.)
 *
 * @param labels        variant names, in the model's output order
 * @param variantToIff  e.g. "C-47" -> "friend", read from iff_mapping.csv
 */
class IffDecider(
    labels: List<String>,
    variantToIff: Map<String, String>,
    private val sureAt: Float = 0.7f,
    private val likelyAt: Float = 0.5f,
) {
    // The group of each model output, or "" if the CSV doesn't give one.
    private val groups = labels.map { variantToIff[it].orEmpty() }

    fun decide(probabilities: FloatArray): IffCall {
        val totals = mutableMapOf<String, Float>()
        for (i in probabilities.indices) {
            if (groups[i].isNotEmpty()) {
                totals[groups[i]] = (totals[groups[i]] ?: 0f) + probabilities[i]
            }
        }
        val best = totals.maxByOrNull { it.value } ?: return IffCall(AMBIGUOUS, 0f)
        return when {
            best.value >= sureAt -> IffCall(best.key, best.value)
            best.value >= likelyAt -> IffCall(best.key, best.value, likely = true)
            else -> IffCall(AMBIGUOUS, best.value)
        }
    }
}

/** Read iff_mapping.csv (variant,family,manufacturer,iff) into variant -> iff. */
fun parseIffCsv(text: String): Map<String, String> {
    val rows = text.trim().lines().map { it.split(",") }
    val variant = rows[0].indexOf("variant")
    val iff = rows[0].indexOf("iff")
    require(variant >= 0 && iff >= 0) { "iff_mapping.csv needs `variant` and `iff` columns" }
    return rows.drop(1).associate { it[variant].trim() to it[iff].trim() }
}
