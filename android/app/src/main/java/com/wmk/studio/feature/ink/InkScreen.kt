package com.wmk.studio.feature.ink

import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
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
import androidx.compose.material.icons.outlined.Badge
import androidx.compose.material.icons.outlined.CheckCircle
import androidx.compose.material.icons.outlined.Close
import androidx.compose.material.icons.outlined.ImageSearch
import androidx.compose.material.icons.outlined.Save
import androidx.compose.material.icons.outlined.Share
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Switch
import androidx.compose.material3.SwitchDefaults
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.wmk.studio.ui.components.GhostButton
import com.wmk.studio.ui.components.humanMillis
import com.wmk.studio.ui.components.KeyValueRow
import com.wmk.studio.ui.components.LabeledField
import com.wmk.studio.ui.components.PrimaryButton
import com.wmk.studio.ui.components.Section
import com.wmk.studio.ui.components.Verdict
import com.wmk.studio.ui.components.Tone
import com.wmk.studio.ui.components.clickableNoIndication
import com.wmk.studio.ui.theme.MonoLabel
import com.wmk.studio.wm.InkState
import com.wmk.studio.wm.InkViewModel
import com.wmk.studio.wm.StampResult

/**
 * Stamp screen — identity first, image second, verdict last.
 * The form is the hero; the result reads like a press proof.
 */
@Composable
fun InkScreen(
    vm: InkViewModel,
    onOpenCamera: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val identity by vm.identity.collectAsStateWithLifecycle()
    val source by vm.source.collectAsStateWithLifecycle()
    val signWithKey by vm.signWithKey.collectAsStateWithLifecycle()
    val state by vm.state.collectAsStateWithLifecycle()
    val hasKey = vm.keyStore.hasKey

    var showSocials by remember { mutableStateOf(identity.socials.isNotEmpty()) }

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

        // ── 01 identity ────────────────────────────────────────────
        Section("01", "Identity payload") {
            LabeledField(
                label = "OWNER",
                value = identity.owner,
                onValueChange = { v -> vm.updateIdentity { it.copy(owner = v) } },
                required = true,
                placeholder = "Name the payload belongs to",
            )
            Spacer(Modifier.height(16.dp))
            LabeledField(
                label = "WEBSITE",
                value = identity.website,
                onValueChange = { v -> vm.updateIdentity { it.copy(website = v) } },
                placeholder = "https://…",
                keyboardType = androidx.compose.ui.text.input.KeyboardType.Uri,
            )
            Spacer(Modifier.height(16.dp))
            LabeledField(
                label = "EMAIL",
                value = identity.email,
                onValueChange = { v -> vm.updateIdentity { it.copy(email = v) } },
                placeholder = "name@example.org",
                keyboardType = androidx.compose.ui.text.input.KeyboardType.Email,
            )
            Spacer(Modifier.height(16.dp))
            LabeledField(
                label = "MESSAGE",
                value = identity.message,
                onValueChange = { v -> vm.updateIdentity { it.copy(message = v) } },
                placeholder = "Optional note carried by the image",
                singleLine = false,
                maxLines = 3,
                imeAction = androidx.compose.ui.text.input.ImeAction.Default,
            )
            Spacer(Modifier.height(16.dp))
            LabeledField(
                label = "ID (OPTIONAL)",
                value = identity.identifier,
                onValueChange = { v -> vm.updateIdentity { it.copy(identifier = v) } },
                placeholder = "Asset or record id",
            )

            Spacer(Modifier.height(14.dp))
            Row(
                verticalAlignment = Alignment.CenterVertically,
                modifier = Modifier.fillMaxWidth(),
            ) {
                Text(
                    text = if (showSocials) "HIDE SOCIAL HANDLES" else "ADD SOCIAL HANDLES",
                    style = MonoLabel,
                    color = MaterialTheme.colorScheme.primary,
                    modifier = Modifier
                        .clip(RoundedCornerShape(2.dp))
                        .clickableNoIndication { showSocials = !showSocials }
                        .padding(vertical = 4.dp, horizontal = 2.dp),
                )
            }
            if (showSocials) {
                Spacer(Modifier.height(10.dp))
                identity.socials.forEachIndexed { i, handle ->
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        LabeledField(
                            label = "HANDLE ${i + 1}",
                            value = handle,
                            onValueChange = { v ->
                                vm.updateIdentity {
                                    it.copy(socials = it.socials.toMutableList().also { l -> l[i] = v })
                                }
                            },
                            placeholder = "@handle or full profile url",
                            modifier = Modifier.weight(1f),
                            imeAction = androidx.compose.ui.text.input.ImeAction.Next,
                        )
                        IconButton(
                            onClick = {
                                vm.updateIdentity {
                                    it.copy(socials = it.socials.toMutableList().also { l -> l.removeAt(i) })
                                }
                            },
                            modifier = Modifier.size(40.dp),
                        ) {
                            Icon(Icons.Outlined.Close, contentDescription = "Remove handle ${i + 1}")
                        }
                    }
                    Spacer(Modifier.height(8.dp))
                }
                Text(
                    text = "+ ADD ANOTHER",
                    style = MonoLabel,
                    color = MaterialTheme.colorScheme.primary,
                    modifier = Modifier
                        .clip(RoundedCornerShape(2.dp))
                        .clickableNoIndication {
                            vm.updateIdentity { it.copy(socials = it.socials + "") }
                        }
                        .padding(vertical = 4.dp, horizontal = 2.dp),
                )
            }

            if (!hasKey) {
                Spacer(Modifier.height(16.dp))
                Verdict(
                    title = "no signing key",
                    detail = "Stamps from this device will be unsigned. Create a key in KEYS to sign them.",
                    tone = Tone.Warn,
                    icon = Icons.Outlined.Badge,
                )
            } else {
                Spacer(Modifier.height(16.dp))
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Column(Modifier.weight(1f)) {
                        Text("SIGN WITH DEVICE KEY", style = MonoLabel,
                            color = MaterialTheme.colorScheme.onSurfaceVariant)
                        Spacer(Modifier.height(3.dp))
                        Text(
                            text = "key id ${vm.keyStore.keyId ?: "—"}",
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    }
                    Switch(
                        checked = signWithKey,
                        onCheckedChange = vm::setSignWithKey,
                        colors = SwitchDefaults.colors(
                            checkedTrackColor = MaterialTheme.colorScheme.primary,
                            checkedThumbColor = MaterialTheme.colorScheme.onPrimary,
                        ),
                    )
                }
            }
        }

        // ── 02 source ──────────────────────────────────────────────
        Section("02", "Source image") {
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
                            "No image yet — pick one or shoot one.",
                            style = MaterialTheme.typography.bodyMedium,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    }
                }
                Spacer(Modifier.height(12.dp))
            } else {
                Box(Modifier.fillMaxWidth()) {
                    Image(
                        bitmap = source!!.asImageBitmap(),
                        contentDescription = "Source image preview",
                        modifier = Modifier
                            .fillMaxWidth()
                            .height(240.dp)
                            .clip(RoundedCornerShape(3.dp)),
                        contentScale = ContentScale.Crop,
                    )
                    IconButton(
                        onClick = vm::clearSource,
                        modifier = Modifier
                            .align(Alignment.TopEnd)
                            .padding(6.dp)
                            .size(32.dp)
                            .background(
                                MaterialTheme.colorScheme.background.copy(alpha = 0.82f),
                                RoundedCornerShape(2.dp),
                            ),
                    ) {
                        Icon(Icons.Outlined.Close, contentDescription = "Remove image", Modifier.size(18.dp))
                    }
                }
                Spacer(Modifier.height(10.dp))
                Text(
                    text = com.wmk.studio.data.ImageCodec.describe(source!!),
                    style = MonoLabel,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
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
        }

        // ── 03 action / result ─────────────────────────────────────
        Section("03", "Stamp") {
            when (val s = state) {
                is InkState.Idle -> {
                    PrimaryButton(
                        text = "Stamp image",
                        icon = Icons.Outlined.Badge,
                        onClick = vm::stamp,
                        enabled = source != null && identity.owner.isNotBlank(),
                    )
                    if (source != null && identity.owner.isBlank()) {
                        Spacer(Modifier.height(8.dp))
                        Text(
                            "Owner is required before stamping.",
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.error,
                        )
                    }
                }

                is InkState.Working -> WorkingBlock(s.step)

                is InkState.Done -> ResultBlock(
                    result = s.result,
                    onSavePng = { vm.save(true) },
                    onSaveJpeg = { vm.save(false) },
                    onAgain = vm::reset,
                )

                is InkState.Failed -> {
                    Verdict(
                        title = "stamp failed",
                        detail = s.message,
                        tone = Tone.Bad,
                    )
                    Spacer(Modifier.height(12.dp))
                    PrimaryButton(text = "Try again", onClick = vm::stamp)
                }
            }
        }
    }
}

@Composable
private fun WorkingBlock(step: String) {
    Row(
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
            text = step.uppercase() + " …",
            style = MonoLabel,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
    }
}

@Composable
private fun ResultBlock(
    result: StampResult,
    onSavePng: () -> Unit,
    onSaveJpeg: () -> Unit,
    onAgain: () -> Unit,
) {
    Verdict(
        title = if (result.signed) "stamped · signed" else "stamped · unsigned",
        detail = if (result.signed) {
            "Payload embedded and signed with key id ${result.keyId}."
        } else {
            "Payload embedded without a signature — extraction works, authenticity does not."
        },
        tone = if (result.signed) Tone.Good else Tone.Warn,
        icon = Icons.Outlined.CheckCircle,
    )

    Spacer(Modifier.height(14.dp))
    Image(
        bitmap = result.image.asImageBitmap(),
        contentDescription = "Stamped image preview",
        modifier = Modifier
            .fillMaxWidth()
            .height(220.dp)
            .clip(RoundedCornerShape(3.dp)),
        contentScale = ContentScale.Crop,
    )

    Spacer(Modifier.height(6.dp))
    KeyValueRow("PSNR", "%.1f dB".format(result.psnrDb))
    KeyValueRow("PAYLOAD", "${result.payloadBytes} bytes")
    KeyValueRow("FRAME", "b=${result.frame.b} · nsym=${result.frame.nsym} · chunks=${result.frame.nchunks}")
    KeyValueRow("EMBED TIME", humanMillis(result.elapsedMs))
    if (result.savedName != null) {
        KeyValueRow(
            "SAVED",
            result.savedName,
            valueColor = MaterialTheme.colorScheme.primary,
        )
    }

    Spacer(Modifier.height(14.dp))
    Row(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
        PrimaryButton(
            text = if (result.savedName != null) "Saved · again" else "Save PNG",
            icon = Icons.Outlined.Save,
            onClick = onSavePng,
            modifier = Modifier.weight(1f),
        )
        GhostButton(
            text = "JPEG 95",
            onClick = onSaveJpeg,
            modifier = Modifier.weight(1f),
            enabled = result.savedName == null,
        )
    }
    Spacer(Modifier.height(10.dp))
    GhostButton(text = "Stamp another", onClick = onAgain, icon = Icons.Outlined.Share)
    Spacer(Modifier.height(4.dp))
    Text(
        text = "Saved to Pictures/WMK. PNG is lossless — keep it as the master; " +
            "JPEG 95 survives re-encoding (measured), lower qualities may not.",
        style = MaterialTheme.typography.bodySmall,
        color = MaterialTheme.colorScheme.onSurfaceVariant,
        maxLines = 3,
        overflow = TextOverflow.Ellipsis,
    )
}
