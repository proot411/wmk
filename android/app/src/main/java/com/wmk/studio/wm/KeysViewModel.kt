package com.wmk.studio.wm

import android.app.Application
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.wmk.studio.data.KeyStore
import com.wmk.watermark.CryptoException
import com.wmk.watermark.Payload
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

sealed interface KeyState {
    data object None : KeyState
    data class Present(
        val keyId: String,
        val publicHex: String,
        val createdAt: Long,
        val canSign: Boolean,
    ) : KeyState
    data class Failed(val message: String) : KeyState
}

/**
 * Key custody screen: generate / inspect / export / import / delete.
 *
 * The private key lives in app-private storage and is shown only after an
 * explicit export action; it is never embedded into a payload — only the
 * 32-byte public key travels inside a stamp.
 */
class KeysViewModel(app: Application) : AndroidViewModel(app) {
    private val store = KeyStore(app)

    private val _state = MutableStateFlow<KeyState>(KeyState.None)
    val state: StateFlow<KeyState> = _state.asStateFlow()

    private val _busy = MutableStateFlow(false)
    val busy: StateFlow<Boolean> = _busy.asStateFlow()

    /** Last exported private PEM (held only while the export sheet is open). */
    private val _exportedPem = MutableStateFlow<String?>(null)
    val exportedPem: StateFlow<String?> = _exportedPem.asStateFlow()

    init {
        refresh()
    }

    fun refresh() {
        if (store.hasKey) {
            val pub = store.exportPublicHex()
            val id = store.keyId
            _state.value = if (pub != null && id != null) {
                KeyState.Present(
                    keyId = id,
                    publicHex = pub,
                    createdAt = store.createdAt,
                    // Pure-Kotlin RFC 8032 (Ed25519.kt): no JCA needed on
                    // any API level, so a stored key can always sign.
                    canSign = true,
                )
            } else {
                KeyState.None
            }
        } else {
            _state.value = KeyState.None
        }
    }

    fun generate() {
        _busy.value = true
        viewModelScope.launch {
            try {
                withContext(Dispatchers.Default) { store.generate() }
                refresh()
            } catch (e: CryptoException) {
                _state.value = KeyState.Failed(e.message ?: "Keypair generation failed.")
            } catch (e: Exception) {
                _state.value = KeyState.Failed("Keypair generation failed: ${e.javaClass.simpleName}")
            } finally {
                _busy.value = false
            }
        }
    }

    fun importPem(pem: String) {
        _busy.value = true
        viewModelScope.launch {
            try {
                withContext(Dispatchers.Default) { store.importPem(pem) }
                refresh()
            } catch (e: CryptoException) {
                _state.value = KeyState.Failed(e.message ?: "That is not a valid PKCS#8 Ed25519 key.")
            } catch (e: Exception) {
                _state.value = KeyState.Failed("Import failed: ${e.javaClass.simpleName}")
            } finally {
                _busy.value = false
            }
        }
    }

    fun exportPrivate() {
        _exportedPem.value = store.exportPrivatePem()
    }

    fun clearExport() {
        _exportedPem.value = null
    }

    fun delete() {
        store.delete()
        _exportedPem.value = null
        refresh()
    }

    /** Key id the decoder should expect — used by the scan screen's pin. */
    fun pinnedKeyId(): String? = store.keyId

    /** Payload size probe for the current identity (shown on the stamp screen). */
    fun probePayloadSize(owner: String): Int? = try {
        Payload.validateForEmbedding(Payload(owner = owner.ifBlank { "owner" }))
    } catch (_: Exception) {
        null
    }
}
