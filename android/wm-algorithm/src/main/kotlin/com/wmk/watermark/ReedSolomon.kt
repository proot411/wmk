package com.wmk.watermark

/**
 * Reed-Solomon over GF(2^8) — a faithful port of `reedsolo.py`
 * (prim 0x11D, generator alpha=2, fcr=0, nsize=255).
 *
 * Polynomials use reedsolo's convention: index 0 is the HIGHEST degree
 * coefficient (big-endian), and operands of [polyAdd] are right-aligned
 * (constant terms line up).
 *
 * The port intentionally mirrors the Python control flow — including the
 * Berlekamp-Massey discrepancy update, the Forney magnitude formula and the
 * Chien/bruteforce root search — so decode results and correction counts are
 * bit-identical to the Python implementation (pinned by rs.json fixtures).
 */
class ReedSolomonException(message: String) : RuntimeException(message)

object ReedSolomon {
    const val FIELD_CHARAC = 255

    // gf_exp is double-sized so multiplication never needs a modulo.
    private val gfLog = IntArray(256)
    private val gfExp = IntArray(510)

    init {
        var x = 1
        for (i in 0 until FIELD_CHARAC) {
            gfExp[i] = x
            gfLog[x] = i
            x = gfMulNoLut(x, 2, 0x11d)
        }
        for (i in FIELD_CHARAC until FIELD_CHARAC * 2) {
            gfExp[i] = gfExp[i - FIELD_CHARAC]
        }
    }

    /** Russian-peasant carry-less multiplication used only to build tables. */
    private fun gfMulNoLut(x0: Int, y0: Int, prim: Int): Int {
        var r = 0
        var x = x0
        var y = y0
        while (y != 0) {
            if (y and 1 != 0) r = r xor x
            y = y shr 1
            x = x shl 1
            if (x and 0x100 != 0) x = x xor prim
        }
        return r
    }

    fun mul(x: Int, y: Int): Int {
        if (x == 0 || y == 0) return 0
        return gfExp[(gfLog[x] + gfLog[y]) % FIELD_CHARAC]
    }

    fun div(x: Int, y: Int): Int {
        if (y == 0) throw ArithmeticException("GF division by zero")
        if (x == 0) return 0
        return gfExp[(gfLog[x] + FIELD_CHARAC - gfLog[y]) % FIELD_CHARAC]
    }

    /** `x ^ power` in GF — Python's `%` on negatives maps to [0, 254]. */
    fun pow(x: Int, power: Int): Int {
        val e = (gfLog[x] * power % FIELD_CHARAC + FIELD_CHARAC) % FIELD_CHARAC
        return gfExp[e]
    }

    fun inverse(x: Int): Int = gfExp[FIELD_CHARAC - gfLog[x]]

    internal fun logOf(x: Int): Int = gfLog[x]
    internal fun expAt(i: Int): Int = gfExp[i]

    // ------------------------------------------------------------- polynomials
    fun polyScale(p: IntArray, x: Int): IntArray = IntArray(p.size) { mul(p[it], x) }

    /** Right-aligned addition (constant terms line up), XOR coefficients. */
    fun polyAdd(p: IntArray, q: IntArray): IntArray {
        val r = IntArray(maxOf(p.size, q.size))
        val offP = r.size - p.size
        for (i in p.indices) r[offP + i] = p[i]
        val offQ = r.size - q.size
        for (i in q.indices) r[offQ + i] = r[offQ + i] xor q[i]
        return r
    }

    fun polyMul(p: IntArray, q: IntArray): IntArray {
        val r = IntArray(p.size + q.size - 1)
        for (j in q.indices) {
            val qj = q[j]
            if (qj == 0) continue
            val lq = gfLog[qj]
            for (i in p.indices) {
                if (p[i] != 0) r[i + j] = r[i + j] xor gfExp[gfLog[p[i]] + lq]
            }
        }
        return r
    }

    /** Horner evaluation; poly[0] is the highest degree. */
    fun polyEval(poly: IntArray, x: Int): Int {
        var y = poly[0]
        for (i in 1 until poly.size) y = mul(y, x) xor poly[i]
        return y
    }

    /** Extended synthetic division; returns (quotient, remainder). */
    fun polyDiv(dividend: IntArray, divisor: IntArray): Pair<IntArray, IntArray> {
        val msgOut = dividend.copyOf()
        for (i in 0 until (dividend.size - (divisor.size - 1))) {
            val coef = msgOut[i]
            if (coef != 0) {
                for (j in 1 until divisor.size) {
                    if (divisor[j] != 0) msgOut[i + j] = msgOut[i + j] xor mul(divisor[j], coef)
                }
            }
        }
        val cut = msgOut.size - (divisor.size - 1)
        return msgOut.copyOfRange(0, maxOf(cut, 0)) to msgOut.copyOfRange(maxOf(cut, 0), msgOut.size)
    }

    // ----------------------------------------------------------------- encode
    /** Generator polynomial g(x) = prod_{i=0}^{nsym-1} (x + alpha^i). */
    fun generatorPoly(nsym: Int): IntArray {
        var g = intArrayOf(1)
        for (i in 0 until nsym) g = polyMul(g, intArrayOf(1, pow(2, i)))
        return g
    }

    /** Extended synthetic division encoder; returns data ++ parity. */
    fun encodeMsg(msgIn: IntArray, nsym: Int, gen: IntArray = generatorPoly(nsym)): IntArray {
        if (msgIn.size + nsym > FIELD_CHARAC) {
            throw ReedSolomonException("Message is too long (${msgIn.size + nsym} when max is $FIELD_CHARAC)")
        }
        val msgOut = IntArray(msgIn.size + nsym)
        System.arraycopy(msgIn, 0, msgOut, 0, msgIn.size)
        val lgen = IntArray(gen.size) { gfLog[gen[it]] }
        for (i in msgIn.indices) {
            val coef = msgOut[i]
            if (coef != 0) {
                val lcoef = gfLog[coef]
                for (j in 1 until gen.size) {
                    msgOut[i + j] = msgOut[i + j] xor gfExp[lcoef + lgen[j]]
                }
            }
        }
        // recopy the original message bytes (overwrite the quotient)
        System.arraycopy(msgIn, 0, msgOut, 0, msgIn.size)
        return msgOut
    }

    // ---------------------------------------------------------------- decode
    fun calcSyndromes(msg: IntArray, nsym: Int): IntArray {
        val synd = IntArray(nsym + 1) // synd[0] = 0 shift, mirrors "[0] + [...]"
        for (i in 0 until nsym) synd[i + 1] = polyEval(msg, pow(2, i))
        return synd
    }

    /** Modified syndromes that hide the erasures (Forney syndromes). */
    private fun forneySyndromes(synd: IntArray, pos: List<Int>, nmess: Int): IntArray {
        val fsynd = synd.copyOfRange(1, synd.size)
        for (i in pos.indices) {
            val x = pow(2, nmess - 1 - pos[i])
            for (j in 0 until fsynd.size - 1) {
                fsynd[j] = mul(fsynd[j], x) xor fsynd[j + 1]
            }
        }
        return fsynd
    }

    /** Berlekamp-Massey; returns the error locator polynomial. */
    private fun findErrorLocator(
        synd: IntArray,
        nsym: Int,
        eraseCount: Int,
    ): IntArray {
        var errLoc = intArrayOf(1)
        var oldLoc = intArrayOf(1)

        val syndShift = if (synd.size > nsym) synd.size - nsym else 0

        for (i in 0 until (nsym - eraseCount)) {
            val k = i + syndShift

            // discrepancy (partial polynomial multiplication, degree K only)
            var delta = synd[k]
            for (j in 1 until errLoc.size) {
                delta = delta xor mul(errLoc[errLoc.size - (j + 1)], synd[k - j])
            }

            oldLoc = oldLoc + intArrayOf(0) // shift

            if (delta != 0) {
                if (oldLoc.size > errLoc.size) {
                    // rule B: 2L <= K
                    val newLoc = polyScale(oldLoc, delta)
                    oldLoc = polyScale(errLoc, inverse(delta))
                    errLoc = newLoc
                }
                errLoc = polyAdd(errLoc, polyScale(oldLoc, delta))
            }
        }

        // drop leading zeros
        var start = 0
        while (start < errLoc.size && errLoc[start] == 0) start++
        errLoc = errLoc.copyOfRange(start, errLoc.size)

        val errs = errLoc.size - 1
        if ((errs - eraseCount) * 2 + eraseCount > nsym) {
            throw ReedSolomonException("Too many errors to correct")
        }
        return errLoc
    }

    /** Errata locator from known positions (errors + erasures). */
    private fun findErrataLocator(ePos: IntArray): IntArray {
        var eLoc = intArrayOf(1)
        for (i in ePos) {
            eLoc = polyMul(eLoc, polyAdd(intArrayOf(1), intArrayOf(pow(2, i), 0)))
        }
        return eLoc
    }

    /** Omega = (synd * errLoc) mod x^(nsym+1) — returns the remainder. */
    private fun findErrorEvaluator(synd: IntArray, errLoc: IntArray, nsym: Int): IntArray {
        val divisor = IntArray(nsym + 2) // [1] + [0]*(nsym+1)
        divisor[0] = 1
        return polyDiv(polyMul(synd, errLoc), divisor).second
    }

    /** Bruteforce Chien search over the codeword positions. */
    private fun findErrors(errLoc: IntArray, nmess: Int): IntArray {
        val errs = errLoc.size - 1
        val errPos = ArrayList<Int>()
        for (i in 0 until nmess) {
            if (polyEval(errLoc, pow(2, i)) == 0) errPos.add(nmess - 1 - i)
        }
        if (errPos.size != errs) {
            throw ReedSolomonException(
                "Too many (or few) errors found by Chien Search for the errata locator polynomial!",
            )
        }
        return errPos.toIntArray()
    }

    /** Forney algorithm: compute error magnitudes and apply them. */
    private fun correctErrata(msgIn: IntArray, synd: IntArray, errPos: List<Int>): IntArray {
        val msg = msgIn.copyOf()
        val coefPos = IntArray(errPos.size) { msg.size - 1 - errPos[it] }
        val errLoc = findErrataLocator(coefPos)
        // Omega, re-reversed for evaluation (mirrors rs_correct_errata)
        // mirrors reedsolo: err_eval = rs_find_error_evaluator(synd[::-1], err_loc, len-1)[::-1],
        // then evaluated as err_eval[::-1] — the two reversals cancel, so we skip both.
        val errEval = findErrorEvaluator(synd.reversedArray(), errLoc, errLoc.size - 1)

        // roots of the errata locator (X values) from the known positions
        val x = IntArray(coefPos.size) { i ->
            val l = FIELD_CHARAC - coefPos[i]
            pow(2, -l)
        }

        val e = IntArray(msg.size)
        for (i in x.indices) {
            val xi = x[i]
            val xiInv = inverse(xi)

            // formal derivative product = Forney denominator
            var errLocPrime = 1
            for (j in x.indices) {
                if (j != i) errLocPrime = mul(errLocPrime, 1 xor mul(xiInv, x[j]))
            }
            if (errLocPrime == 0) {
                throw ReedSolomonException(
                    "Decoding failed: Forney algorithm could not properly detect where the errors are located (errata locator prime is 0).",
                )
            }

            var y = polyEval(errEval, xiInv) // numerator
            y = mul(pow(xi, 1), y) // fcr adjustment (fcr = 0 -> xi^1)
            val magnitude = div(y, errLocPrime)
            e[errPos[i]] = magnitude
        }
        return polyAdd(msg, e)
    }

    /**
     * Main decoding function (mirrors `rs_correct_msg`): Forney syndromes +
     * Berlekamp-Massey + Chien + Forney correction, then a syndrome check.
     *
     * Returns `(data, ecc, errataPositions)`.
     */
    fun correctMsg(msgIn: IntArray, nsym: Int, erasePos0: List<Int>): Triple<IntArray, IntArray, List<Int>> {
        if (msgIn.size > FIELD_CHARAC) {
            throw ReedSolomonException("Message is too long (${msgIn.size} when max is $FIELD_CHARAC)")
        }
        val msg = msgIn.copyOf()
        val erasePos = erasePos0.sorted()
        for (e in erasePos) msg[e] = 0
        if (erasePos.size > nsym) throw ReedSolomonException("Too many erasures to correct")

        var synd = calcSyndromes(msg, nsym)
        if (synd.max() == 0) {
            // no errors (erasures zeroed into a valid codeword)
            return Triple(
                msg.copyOfRange(0, msg.size - nsym),
                msg.copyOfRange(msg.size - nsym, msg.size),
                erasePos,
            )
        }

        val fsynd = forneySyndromes(synd, erasePos, msg.size)
        val errLoc = findErrorLocator(fsynd, nsym, eraseCount = erasePos.size)
        val errPos = findErrors(errLoc.reversedArray(), msg.size)

        val corrected = correctErrata(msg, synd, erasePos + errPos.toList())

        synd = calcSyndromes(corrected, nsym)
        if (synd.max() != 0) throw ReedSolomonException("Could not correct message")

        return Triple(
            corrected.copyOfRange(0, corrected.size - nsym),
            corrected.copyOfRange(corrected.size - nsym, corrected.size),
            erasePos + errPos.toList(),
        )
    }

    /** Convenience wrapper mirroring `RSCodec.decode` for a single chunk. */
    fun decodeChunk(cw: IntArray, nsym: Int, erasePos: List<Int>): Pair<IntArray, List<Int>> {
        val (data, _, errata) = correctMsg(cw, nsym, erasePos)
        return data to errata
    }
}
