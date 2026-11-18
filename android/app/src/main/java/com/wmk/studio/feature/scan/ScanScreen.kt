package com.wmk.studio.feature.scan

import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Image
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.AddAPhoto
import androidx.compose.material.icons.outlined.Archive
import androidx.compose.material.icons.outlined.Cancel
import androidx.compose.material.icons.outlined.GppBad
import androidx.compose.material.icons.outlined.GppGood
import androidx.compose.material.icons.outlined.HelpOutline
import androidx.compose.material.icons.outlined.ImageSearch
import androidx.compose.material.icons.outlined.Search
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Switch
import androidx.compose.material3.SwitchDefaults
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.wmk.studio.data.ImageCodec
import com.wmk.studio.ui.components.GhostButton
import com.wmk.studio.ui.components.humanMillis
import com.wmk.studio.ui.components.KeyValueRow
import com.wmk.studio.ui.components.MonoNote
import com.wmk.studio.ui.components.PrimaryButton
import com.wmk.studio.ui.components.Section
import com.wmk.studio.ui.components.Tone
import com.wmk.studio.ui.components.Verdict
import com.wmk.studio.ui.theme.MonoLabel
import com.wmk.studio.wm.ScanState
import com.wmk.studio.wm.ScanViewModel

/**
 * Scan screen — extraction report.
 *
 * Every readout keeps the three facts apart: what was extracted, whether
 * the signature verifies, and whether it was made by *this* device's key.
 */
@Composable
fun ScanScreen(
    vm: ScanViewModel,
    onOpenCamera: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val source by vm.source.collectAsStateWithLifecycle()
    val state by vm.state.collectAsStateWithLifecycle()
    val auto by vm.auto.collectAsStateWithLifecycle()

    val pickImage = rememberLauncherForActivityResult(
        ActivityResultContracts.GetContent(),
    ) { uri -> if (uri != null) vm.loadSource(uri) }

    Column(
        modifier = modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(horizontal = 20.dp)
            .padding(bottom = 32.dp),
        verticalArrangement = Arrangement.spacedBy(28.dp),
    ) {
        Spacer(Modifier.height(4.dp))

        // ── 01 input ───────────────────────────────────────────────
        Section("01", "Image to read") {
            if (source == null) {
                Box(
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(168.dp)
                        .border(1.dp, MaterialTheme.colorScheme.outline, RoundedCornerShape(3.dp)),
                    contentAlignment = Alignment.Center,
                ) {
                    Column(horizontalAlignment = Alignment.CenterHorizontally) {
                        Icon(
                            Icons.Outlined.ImageSearch,
                            contentDescription = null,
                            tint = MaterialTheme.colorScheme.onSurfaceVariant.copy(alpha = 0.55f),
                            modifier = Modifier.size(30.dp),
                        )
                        Spacer(Modifier.height(10.dp))
                        Text(
                            "Drop in a photo to look for a stamp.",
                            style = MaterialTheme.typography.bodyMedium,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    }
                }
                Spacer(Modifier.height(12.dp))
            } else {
                Image(
                    bitmap = source!!.asImageBitmap(),
                    contentDescription = "Image under examination",
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(220.dp)
                        .clip(RoundedCornerShape(3.dp)),
                    contentScale = ContentScale.Crop,
                )
                Spacer(Modifier.height(10.dp))
                Text(ImageCodec.describe(source!!), style = MonoLabel,
                    color = MaterialTheme.colorScheme.onSurfaceVariant)
                Spacer(Modifier.height(12.dp))
            }

            Row(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                GhostButton(
                    text = "Gallery",
                    icon = Icons.Outlined.Archive,
                    onClick = { pickImage.launch("image/*") },
                    modifier = Modifier.weight(1f),
                )
                GhostButton(
                    text = "Camera",
                    icon = Icons.Outlined.AddAPhoto,
                    onClick = onOpenCamera,
                    modifier = Modifier.weight(1f),
                )
            }

            Spacer(Modifier.height(14.dp))
            Row(
                modifier = Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Column(Modifier.weight(1f)) {
                    Text("WIDE SEARCH", style = MonoLabel,
                        color = MaterialTheme.colorScheme.onSurfaceVariant)
                    Spacer(Modifier.height(3.dp))
                    Text(
                        "Also tries ±2° rotation and 1.3–2× scale hypotheses. " +
                            "Slower, catches camera-shot prints.",
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
                Switch(
                    checked = auto,
                    onCheckedChange = vm::setAuto,
                    colors = SwitchDefaults.colors(
                        checkedTrackColor = MaterialTheme.colorScheme.primary,
                        checkedThumbColor = MaterialTheme.colorScheme.onPrimary,
                    ),
                )
            }
        }

        // ── 02 read ────────────────────────────────────────────────
        Section("02", "Read") {
            when (val s = state) {
                is ScanState.Idle -> PrimaryButton(
                    text = "Read image",
                    icon = Icons.Outlined.Search,
                    onClick = vm::scan,
                    enabled = source != null,
                )

                is ScanState.Working -> Row(
                    modifier = Modifier.fillMaxWidth(),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    CircularProgressIndicator(
                        modifier = Modifier.size(18.dp),
                        strokeWidth = 2.dp,
                        color = MaterialTheme.colorScheme.primary,
                    )
                    Spacer(Modifier.width(12.dp))
                    Text(
                        text = s.step.uppercase() + " …",
                        style = MonoLabel,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }

                is ScanState.Found -> FoundBlock(s, onAgain = vm::reset)

                is ScanState.Corrupt -> {
                    Verdict(
                        title = "frame found · payload unreadable",
                        detail = "A watermark frame was detected but its payload could not be " +
                            "reconstructed — it may be damaged or from an incompatible version. " +
                            "(${s.detail})",
                        tone = Tone.Bad,
                        icon = Icons.Outlined.GppBad,
                    )
                    Spacer(Modifier.height(12.dp))
                    GhostButton(text = "Read another", onClick = vm::reset)
                }

                is ScanState.NotFound -> {
                    Verdict(
                        title = "no watermark found",
                        detail = "No frame survived in this image. Either it was never stamped, " +
                            "or it was transformed beyond the format's limits " +
                            "(heavy crop, JPEG below ~50, deep resize).",
                        tone = Tone.Neutral,
                        icon = Icons.Outlined.HelpOutline,
                    )
                    Spacer(Modifier.height(12.dp))
                    GhostButton(text = "Try another image", onClick = vm::reset)
                }

                is ScanState.Failed -> {
                    Verdict(
                        title = "read failed",
                        detail = s.message,
                        tone = Tone.Bad,
                        icon = Icons.Outlined.Cancel,
                    )
                    Spacer(Modifier.height(12.dp))
                    PrimaryButton(text = "Try again", onClick = vm::scan)
                }
            }
        }

        // ── 03 proof boundary ──────────────────────────────────────
        Section("03", "What this proves") {
            MonoNote(
                "EXTRACTION shows bytes carried by the pixels. VERIFICATION shows those " +
                    "bytes were signed by the matching private key. NEITHER proves who " +
                    "physically made the image — a signed stamp can be copied onto other " +
                    "content by anyone who can read it (replay). Treat the key id as the " +
                    "strongest offline signal, not as a notary.",
            )
        }
    }
}

@Composable
private fun FoundBlock(s: ScanState.Found, onAgain: () -> Unit) {
    val outcome = s.outcome
    val payload = outcome.payload
    val verify = outcome.verify

    // 1) extraction verdict
    Verdict(
        title = "payload extracted",
        detail = "Recovered in ${humanMillis(outcome.elapsedMs)}" +
            (outcome.sourceLabel?.let { " from $it" } ?: "") +
            ". Confidence ${(outcome.result.confidence * 100).toFixed1()}% · " +
            "${outcome.result.rsCorrections} RS corrections.",
        tone = Tone.Accent,
        icon = Icons.Outlined.Search,
    )

    Spacer(Modifier.height(12.dp))

    // 2) signature verdict — kept separate from extraction
    when {
        verify == null || !verify.hasSignature -> Verdict(
            title = "unsigned payload",
            detail = "No Ed25519 signature is present. The fields below were recovered, " +
                "but anyone could have produced them.",
            tone = Tone.Warn,
            icon = Icons.Outlined.HelpOutline,
        )

        verify.signatureValid == true && verify.keyIdMatch == false -> Verdict(
            title = "signed · foreign key",
            detail = "Signature is valid for key ${payload?.keyId ?: "?"}, which is not " +
                "this device's key (${outcome.pinnedKeyId}). Authentic as that key's stamp.",
            tone = Tone.Warn,
            icon = Icons.Outlined.GppGood,
        )

        verify.signatureValid == true -> Verdict(
            title = "signature verified",
            detail = "Signed by this device's key id ${payload?.keyId ?: outcome.pinnedKeyId} · " +
                "offline Ed25519 check passed.",
            tone = Tone.Good,
            icon = Icons.Outlined.GppGood,
        )

        else -> Verdict(
            title = "signature invalid",
            detail = "A signature is present, but it verifies under neither this " +
                "device's key nor the key embedded in the payload — the content was " +
                "modified after signing, or it was forged.",
            tone = Tone.Bad,
            icon = Icons.Outlined.GppBad,
        )
    }

    Spacer(Modifier.height(14.dp))

    // 3) the fields themselves — inert, never auto-opened
    if (payload != null) {
        payload.owner.takeIf { it.isNotBlank() }?.let {
            KeyValueRow("OWNER", it, valueColor = MaterialTheme.colorScheme.onSurface)
        }
        payload.website.takeIf { it.isNotBlank() }?.let { KeyValueRow("WEBSITE", it) }
        payload.email.takeIf { it.isNotBlank() }?.let { KeyValueRow("EMAIL", it) }
        payload.socials.forEach { KeyValueRow("SOCIAL", it) }
        payload.message.takeIf { it.isNotBlank() }?.let { KeyValueRow("MESSAGE", it) }
        payload.identifier.takeIf { it.isNotBlank() }?.let { KeyValueRow("ID", it) }
        payload.keyId?.let { kid ->
            KeyValueRow(
                "KEY ID",
                kid + if (verify?.keyIdMatch == true) "  · matches device"
                else if (verify?.keyIdMatch == false) "  · different key" else "",
                valueColor = when (verify?.keyIdMatch) {
                    true -> MaterialTheme.colorScheme.primary
                    false -> MaterialTheme.colorScheme.onSurfaceVariant
                    null -> MaterialTheme.colorScheme.onSurface
                },
            )
        }
        KeyValueRow("FORMAT", "spec v${payload.version} · ${payload.raw.size} B wire")
    }

    Spacer(Modifier.height(6.dp))
    MonoNote(
        "Website and email are plain text here — this app never opens links " +
            "found inside a payload. Copy them out yourself if you trust the key id.",
    )

    Spacer(Modifier.height(14.dp))
    GhostButton(text = "Read another image", onClick = onAgain)
}

private fun Double.toFixed1(): String = "%.1f".format(this)
