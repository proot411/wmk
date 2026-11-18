package com.wmk.studio.wm

import android.app.Application
import android.graphics.Bitmap
import android.net.Uri
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.wmk.studio.data.ImageCodec
import com.wmk.studio.data.KeyStore
import com.wmk.watermark.Crypto
import com.wmk.watermark.EngineException
import com.wmk.watermark.ImageDecodeResult
import com.wmk.watermark.Payload
import com.wmk.watermark.PayloadException
import com.wmk.watermark.VerifyResult
import com.wmk.watermark.WatermarkImage
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/** What the reader concluded — extraction and verification stay distinct. */
data class ScanOutcome(
    val payload: Payload?,
    val verify: VerifyResult?,
    val result: ImageDecodeResult,
    val elapsedMs: Long,
    val pinnedKeyId: String?,
    val sourceLabel: String?,
)

sealed interface ScanState {
    data object Idle : ScanState
    data class Working(val step: String) : ScanState
    data class Found(val outcome: ScanOutcome) : ScanState
    /** Watermark region found but payload unparseable/corrupt. */
    data class Corrupt(val detail: String, val outcome: ScanOutcome) : ScanState
    data object NotFound : ScanState
    data class Failed(val message: String) : ScanState
}

/**
 * Scan screen: image → extraction → optional signature verdict.
 *
 * Three separate facts are surfaced and never conflated:
 *  1. a payload was *extracted* (bytes survived the transform),
 *  2. its Ed25519 signature *verifies* (offline, against the embedded key),
 *  3. the embedded key matches the device key (pinned key id).
 * None of the three alone is legal proof — the UI says so.
 */
class ScanViewModel(app: Application) : AndroidViewModel(app) {
    val keyStore = KeyStore(app)

    private val _source = MutableStateFlow<Bitmap?>(null)
    val source: StateFlow<Bitmap?> = _source.asStateFlow()

    private val _sourceLabel = MutableStateFlow<String?>(null)
    val sourceLabel: StateFlow<String?> = _sourceLabel.asStateFlow()

    private val _state = MutableStateFlow<ScanState>(ScanState.Idle)
    val state: StateFlow<ScanState> = _state.asStateFlow()

    private val _auto = MutableStateFlow(true)
    val auto: StateFlow<Boolean> = _auto.asStateFlow()

    fun setAuto(on: Boolean) {
        _auto.value = on
    }

    fun setSource(bitmap: Bitmap, label: String?) {
        _source.value = ImageCodec.fit(bitmap)
        _sourceLabel.value = label
        _state.value = ScanState.Idle
    }

    fun clearSource() {
        _source.value?.recycle()
        _source.value = null
        _sourceLabel.value = null
        _state.value = ScanState.Idle
    }

    fun loadSource(uri: Uri) {
        _state.value = ScanState.Working("reading image")
        viewModelScope.launch {
            val bmp = withContext(Dispatchers.IO) {
                runCatching { ImageCodec.load(getApplication(), uri) }.getOrNull()
            }
            if (bmp == null) {
                _state.value = ScanState.Failed("Could not read that image.")
            } else {
                setSource(bmp, null)
            }
        }
    }

    /** Run extraction. Heavy work off the main thread. */
    fun scan() {
        val source = _source.value ?: run {
            _state.value = ScanState.Failed("Pick an image to read first.")
            return
        }
        val pinned = keyStore.publicKeyRaw()
        val pinnedId = keyStore.keyId
        val auto = _auto.value

        _state.value = ScanState.Working("searching for frame")
        viewModelScope.launch {
            try {
                val t0 = System.nanoTime()
                val res = withContext(Dispatchers.Default) {
                    val raster = ImageCodec.toRaster(source)
                    WatermarkImage.decodeArray(
                        raster,
                        providedPubkey = pinned,
                        auto = auto,
                    )
                }
                val elapsed = (System.nanoTime() - t0) / 1_000_000

                val outcome = ScanOutcome(
                    payload = res.payload,
                    // pinned-first, embedded-key fallback: a valid foreign
                    // signature must not read as "forged" on the SCAN screen
                    verify = res.payloadBytes?.let { Crypto.verifyWithPin(it, pinned) }
                        ?: res.verify,
                    result = res,
                    elapsedMs = elapsed,
                    pinnedKeyId = pinnedId,
                    sourceLabel = _sourceLabel.value,
                )

                _state.value = when {
                    res.found && res.payload != null -> ScanState.Found(outcome)
                    res.found && res.payload == null -> ScanState.Corrupt(
                        res.error ?: "payload bytes recovered but not parseable",
                        outcome,
                    )
                    else -> ScanState.NotFound
                }
            } catch (e: EngineException) {
                _state.value = ScanState.Failed(e.message ?: "Image too small to read.")
            } catch (e: PayloadException) {
                _state.value = ScanState.Corrupt(e.message ?: "payload parse failed", nullOutcome())
            } catch (e: OutOfMemoryError) {
                _state.value = ScanState.Failed("Out of memory — try a smaller image.")
            } catch (e: Exception) {
                _state.value = ScanState.Failed("Read failed: ${e.javaClass.simpleName}")
            }
        }
    }

    private fun nullOutcome() = ScanOutcome(
        payload = null,
        verify = null,
        result = ImageDecodeResult(found = false),
        elapsedMs = 0,
        pinnedKeyId = keyStore.keyId,
        sourceLabel = _sourceLabel.value,
    )

    /** Verify a recovered payload against an explicit public key (paste flow). */
    fun verifyWithPinned(raw: ByteArray, pubHex: String): VerifyResult? = try {
        val pub = pubHex.trim().replace(Regex("[^0-9a-fA-F]"), "")
        if (pub.length != 64) null
        else Crypto.verifyPayloadBytes(raw, hexToBytes(pub))
    } catch (_: Exception) {
        null
    }

    private fun hexToBytes(hex: String): ByteArray =
        ByteArray(hex.length / 2) { hex.substring(it * 2, it * 2 + 2).toInt(16).toByte() }

    fun reset() {
        _state.value = ScanState.Idle
    }

    override fun onCleared() {
        _source.value?.recycle()
        super.onCleared()
    }
}
