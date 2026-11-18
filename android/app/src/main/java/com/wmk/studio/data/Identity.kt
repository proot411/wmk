package com.wmk.studio.data

import android.content.Context
import android.content.SharedPreferences
import androidx.core.content.edit
import com.wmk.watermark.Payload

/**
 * The identity form that gets stamped: owner, website, socials, email,
 * message, optional id. Persisted so repeated stamps are one tap.
 */
data class Identity(
    val owner: String = "",
    val website: String = "",
    val socials: List<String> = emptyList(),
    val email: String = "",
    val message: String = "",
    val identifier: String = "",
) {
    val isEmpty: Boolean
        get() = owner.isBlank() && website.isBlank() && socials.isEmpty() &&
            email.isBlank() && message.isBlank() && identifier.isBlank()

    /** Build the wire payload (unsigned). */
    fun toPayload(): Payload = Payload(
        owner = owner.trim(),
        website = website.trim(),
        socials = socials.map { it.trim() }.filter { it.isNotEmpty() }.toMutableList(),
        email = email.trim(),
        message = message.trim(),
        identifier = identifier.trim(),
    )
}

class IdentityStore(context: Context) {
    private val prefs: SharedPreferences =
        context.applicationContext.getSharedPreferences("wmk.identity", Context.MODE_PRIVATE)

    fun load(): Identity = Identity(
        owner = prefs.getString("owner", "") ?: "",
        website = prefs.getString("website", "") ?: "",
        socials = (prefs.getString("socials", "") ?: "")
            .split('\n')
            .filter { it.isNotBlank() },
        email = prefs.getString("email", "") ?: "",
        message = prefs.getString("message", "") ?: "",
        identifier = prefs.getString("identifier", "") ?: "",
    )

    fun save(identity: Identity) {
        prefs.edit {
            putString("owner", identity.owner)
            putString("website", identity.website)
            putString("socials", identity.socials.joinToString("\n"))
            putString("email", identity.email)
            putString("message", identity.message)
            putString("identifier", identity.identifier)
        }
    }
}
