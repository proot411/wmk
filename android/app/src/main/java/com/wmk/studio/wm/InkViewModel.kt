package com.wmk.studio.wm

import android.app.Application
import android.graphics.Bitmap
import android.net.Uri
import android.util.Log
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.wmk.studio.data.Identity
import com.wmk.studio.data.IdentityStore
import com.wmk.studio.data.ImageCodec
import com.wmk.studio.data.KeyStore
import com.wmk.watermark.Crypto
import com.wmk.watermark.EngineException
import com.wmk.watermark.Frame
import com.wmk.watermark.PayloadException
import com.wmk.watermark.WatermarkImage
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/** Outcome of one stamping run. */
data class StampResult(
    val image: Bitmap,
    val original: Bitmap,
    val psnrDb: Double,
    val payloadBytes: Int,
    val frame: Frame,
    val signed: Boolean,
    val keyId: String?,
    val elapsedMs: Long,
    val savedName: String?,
)

sealed interface InkState {
    data object Idle : InkState
    data class Working(val step: String) : InkState
    data class Done(val result: StampResult) : InkState
    data class Failed(val message: String) : InkState
}

/** Everything one embed run produced, bundled for the state machine. */
private data class EmbedWork(
    val image: Bitmap,
    val frame: Frame,
    val elapsedMs: Long,
    val payloadSize: Int,
)

/**
 * Stamp screen: identity form → source image → embed → save.
 *
 * Signing happens only when a device key exists and the toggle is on;
 * the private key never touches the payload, only [Crypto.signPayload].
 */
class InkViewModel(app: Application) : AndroidViewModel(app) {
    private val identityStore = IdentityStore(app)
    val keyStore = KeyStore(app)

    private val _identity = MutableStateFlow(identityStore.load())
    val identity: StateFlow<Identity> = _identity.asStateFlow()

    private val _source = MutableStateFlow<Bitmap?>(null)
    val source: StateFlow<Bitmap?> = _source.asStateFlow()

    private val _sourceLabel = MutableStateFlow<String?>(null)
    val sourceLabel: StateFlow<String?> = _sourceLabel.asStateFlow()

    private val _signWithKey = MutableStateFlow(true)
    val signWithKey: StateFlow<Boolean> = _signWithKey.asStateFlow()

    private val _state = MutableStateFlow<InkState>(InkState.Idle)
    val state: StateFlow<InkState> = _state.asStateFlow()

    fun updateIdentity(transform: (Identity) -> Identity) {
        _identity.update { transform(it) }
        identityStore.save(_identity.value)
    }

    fun setSignWithKey(on: Boolean) {
        _signWithKey.value = on
    }

    fun setSource(bitmap: Bitmap, label: String?) {
        _source.value = ImageCodec.fit(bitmap)
        _sourceLabel.value = label
        _state.value = InkState.Idle
    }

    fun clearSource() {
        _source.value?.recycle()
        _source.value = null
        _sourceLabel.value = null
        _state.value = InkState.Idle
    }

    /** Load a gallery/camera uri as the source image. */
    fun loadSource(uri: Uri) {
        _state.value = InkState.Working("reading image")
        viewModelScope.launch {
            val bmp = withContext(Dispatchers.IO) {
                runCatching { ImageCodec.load(getApplication(), uri) }
                    .onFailure { Log.e("WMK", "source load failed: $uri", it) }
                    .getOrNull()
            }
            if (bmp == null) {
                Log.e("WMK", "source load returned null for $uri")
                _state.value = InkState.Failed("Could not read that image.")
            } else {
                setSource(bmp, null)
            }
        }
    }

    /** Run the embed. Everything heavy happens off the main thread. */
    fun stamp() {
        val source = _source.value ?: run {
            _state.value = InkState.Failed("Pick a source image first.")
            return
        }
        val identity = _identity.value
        if (identity.owner.isBlank()) {
            _state.value = InkState.Failed("Owner is required — it is the payload's anchor field.")
            return
        }
        _state.value = InkState.Working("building payload")
        viewModelScope.launch {
            try {
                val sign = _signWithKey.value && keyStore.hasKey
                val keyId = if (sign) keyStore.keyId else null

                val work = withContext(Dispatchers.Default) {
                    val payload = identity.toPayload()
                    val signed = if (sign) {
                        val material = keyStore.load()
                            ?: throw IllegalStateException("key disappeared")
                        Crypto.signPayload(payload, material)
                    } else {
                        payload
                    }
                    // Validate before touching pixels: cheap, exact errors.
                    val payloadSize = com.wmk.watermark.Payload.validateForEmbedding(signed)

                    val raster = ImageCodec.toRaster(source)
                    val t0 = System.nanoTime()
                    val (stamped, built) = WatermarkImage.embedArray(raster, signed)
                    val t1 = System.nanoTime()
                    EmbedWork(ImageCodec.toBitmap(stamped), built, (t1 - t0) / 1_000_000, payloadSize)
                }

                _state.value = InkState.Working("measuring quality")
                val quality = withContext(Dispatchers.Default) {
                    ImageCodec.psnr(source, work.image)
                }

                _state.value = InkState.Done(
                    StampResult(
                        image = work.image,
                        original = source,
                        psnrDb = quality,
                        payloadBytes = work.payloadSize,
                        frame = work.frame,
                        signed = sign,
                        keyId = keyId,
                        elapsedMs = work.elapsedMs,
                        savedName = null,
                    ),
                )
            } catch (e: PayloadException) {
                _state.value = InkState.Failed(e.message ?: "Invalid payload.")
            } catch (e: EngineException) {
                _state.value = InkState.Failed(e.message ?: "Image cannot carry this frame.")
            } catch (e: IllegalStateException) {
                _state.value = InkState.Failed(e.message ?: "Signing key unavailable.")
            } catch (e: OutOfMemoryError) {
                _state.value = InkState.Failed("Out of memory — try a smaller image.")
            } catch (e: Exception) {
                _state.value = InkState.Failed("Stamp failed: ${e.javaClass.simpleName}")
            }
        }
    }

    /** Save the stamped image to Pictures/WMK; PNG lossless by default. */
    fun save(formatPng: Boolean) {
        val current = _state.value as? InkState.Done ?: return
        val result = current.result
        _state.value = InkState.Working("saving")
        viewModelScope.launch {
            try {
                val bytes = withContext(Dispatchers.IO) {
                    if (formatPng) ImageCodec.png(result.image) else ImageCodec.jpeg(result.image, 95)
                }
                val ext = if (formatPng) "png" else "jpg"
                val name = "wmk_${System.currentTimeMillis()}.$ext"
                val mime = if (formatPng) "image/png" else "image/jpeg"
                val uri = withContext(Dispatchers.IO) {
                    ImageCodec.saveToGallery(getApplication(), bytes, mime, name)
                }
                if (uri == null) {
                    _state.value = InkState.Failed("Could not write to Pictures/WMK.")
                } else {
                    _state.value = InkState.Done(result.copy(savedName = name))
                }
            } catch (e: Exception) {
                _state.value = InkState.Failed("Save failed: ${e.javaClass.simpleName}")
            }
        }
    }

    fun reset() {
        _state.value = InkState.Idle
    }

    override fun onCleared() {
        _source.value?.recycle()
        super.onCleared()
    }
}
