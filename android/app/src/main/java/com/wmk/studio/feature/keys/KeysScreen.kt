package com.wmk.studio.feature.keys

import androidx.compose.foundation.layout.Arrangement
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
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.ContentCopy
import androidx.compose.material.icons.outlined.DeleteOutline
import androidx.compose.material.icons.outlined.FileDownload
import androidx.compose.material.icons.outlined.FileUpload
import androidx.compose.material.icons.outlined.Key
import androidx.compose.material.icons.outlined.Password
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalClipboardManager
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.wmk.studio.ui.components.GhostButton
import com.wmk.studio.ui.components.KeyValueRow
import com.wmk.studio.ui.components.LabeledField
import com.wmk.studio.ui.components.MonoNote
import com.wmk.studio.ui.components.PrimaryButton
import com.wmk.studio.ui.components.Section
import com.wmk.studio.ui.components.Tone
import com.wmk.studio.ui.components.Verdict
import com.wmk.studio.ui.theme.MonoLabel
import com.wmk.studio.wm.KeyState
import com.wmk.studio.wm.KeysViewModel
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * Keys screen — device key custody.
 *
 * The public half is safe to display and copy; the private half is only
 * revealed by an explicit export, with the consequences spelled out.
 */
@Composable
fun KeysScreen(vm: KeysViewModel, modifier: Modifier = Modifier) {
    val state by vm.state.collectAsStateWithLifecycle()
    val busy by vm.busy.collectAsStateWithLifecycle()
    val exportedPem by vm.exportedPem.collectAsStateWithLifecycle()
    val clipboard = LocalClipboardManager.current

    var showImport by remember { mutableStateOf(false) }
    var importText by remember { mutableStateOf("") }
    var confirmDelete by remember { mutableStateOf(false) }

    Column(
        modifier = modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(horizontal = 20.dp)
            .padding(bottom = 32.dp),
        verticalArrangement = Arrangement.spacedBy(28.dp),
    ) {
        Spacer(Modifier.height(4.dp))

        when (val s = state) {
            is KeyState.None -> {
                Section("01", "Device key") {
                    Verdict(
                        title = "no key yet",
                        detail = "A key pair lets this device sign the stamps it makes, so " +
                            "anyone reading them can check the signature offline against " +
                            "your public key.",
                        tone = Tone.Warn,
                        icon = Icons.Outlined.Key,
                    )
                    Spacer(Modifier.height(16.dp))
                    PrimaryButton(
                        text = "Generate Ed25519 key",
                        icon = Icons.Outlined.Key,
                        onClick = vm::generate,
                        enabled = !busy,
                    )
                }
            }

            is KeyState.Present -> {
                Section("01", "Device key") {
                    Verdict(
                        title = "key active",
                        detail = "Stamps signed with this key verify offline against its " +
                            "public half. The private half never enters a payload.",
                        tone = Tone.Good,
                        icon = Icons.Outlined.Key,
                    )
                    Spacer(Modifier.height(14.dp))
                    KeyValueRow("KEY ID", s.keyId, valueColor = MaterialTheme.colorScheme.primary)
                    KeyValueRow(
                        "CREATED",
                        if (s.createdAt > 0) {
                            SimpleDateFormat("yyyy-MM-dd HH:mm", Locale.US).format(Date(s.createdAt))
                        } else {
                            "—"
                        },
                    )
                    KeyValueRow("ALGORITHM", "Ed25519 · RFC 8032 · on-device")
                    Spacer(Modifier.height(12.dp))

                    Text("PUBLIC KEY (32 BYTES, HEX)", style = MonoLabel,
                        color = MaterialTheme.colorScheme.onSurfaceVariant)
                    Spacer(Modifier.height(6.dp))
                    MonoNote(s.publicHex)
                    Spacer(Modifier.height(10.dp))
                    GhostButton(
                        text = "Copy public key",
                        icon = Icons.Outlined.ContentCopy,
                        onClick = {
                            clipboard.setText(AnnotatedString(s.publicHex))
                        },
                    )

                    Spacer(Modifier.height(14.dp))
                    MonoNote(
                        "Share the public key freely — it only lets others verify your " +
                            "signatures. Nothing in it can create one.",
                    )
                }

                Section("02", "Private key") {
                    MonoNote(
                        "Stored in this app's private storage. Export only when you must " +
                            "back it up or move it — anyone holding it can sign as you.",
                    )
                    Spacer(Modifier.height(12.dp))
                    GhostButton(
                        text = "Export private key",
                        icon = Icons.Outlined.FileUpload,
                        onClick = vm::exportPrivate,
                    )
                    Spacer(Modifier.height(10.dp))
                    GhostButton(
                        text = "Import a different key",
                        icon = Icons.Outlined.FileDownload,
                        onClick = { showImport = !showImport },
                    )

                    if (exportedPem != null) {
                        Spacer(Modifier.height(14.dp))
                        Verdict(
                            title = "private key — handle carefully",
                            detail = "This is the full PKCS#8 private key. Copying it puts it " +
                                "on the clipboard; clear the clipboard when done.",
                            tone = Tone.Bad,
                            icon = Icons.Outlined.Password,
                        )
                        Spacer(Modifier.height(10.dp))
                        MonoNote(exportedPem!!)
                        Spacer(Modifier.height(10.dp))
                        Row(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                            GhostButton(
                                text = "Copy",
                                icon = Icons.Outlined.ContentCopy,
                                onClick = {
                                    clipboard.setText(AnnotatedString(exportedPem ?: ""))
                                },
                                modifier = Modifier.weight(1f),
                            )
                            GhostButton(
                                text = "Hide",
                                onClick = vm::clearExport,
                                modifier = Modifier.weight(1f),
                            )
                        }
                    }

                    if (showImport) {
                        Spacer(Modifier.height(14.dp))
                        LabeledField(
                            label = "PASTE PKCS#8 PEM",
                            value = importText,
                            onValueChange = { importText = it },
                            placeholder = "-----BEGIN PRIVATE KEY-----",
                            singleLine = false,
                            maxLines = 8,
                            imeAction = androidx.compose.ui.text.input.ImeAction.Default,
                        )
                        Spacer(Modifier.height(10.dp))
                        Row(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                            PrimaryButton(
                                text = "Import",
                                onClick = {
                                    vm.importPem(importText)
                                    importText = ""
                                    showImport = false
                                },
                                enabled = importText.isNotBlank() && !busy,
                                modifier = Modifier.weight(1f),
                            )
                            GhostButton(
                                text = "Cancel",
                                onClick = {
                                    showImport = false
                                    importText = ""
                                },
                                modifier = Modifier.weight(1f),
                            )
                        }
                    }
                }

                Section("03", "Danger zone") {
                    if (!confirmDelete) {
                        GhostButton(
                            text = "Delete key pair",
                            icon = Icons.Outlined.DeleteOutline,
                            danger = true,
                            onClick = { confirmDelete = true },
                        )
                    } else {
                        Verdict(
                            title = "delete this key?",
                            detail = "Stamps already made with it will still extract, but their " +
                                "signatures can never be re-verified once the public key is gone " +
                                "unless someone else saved it. This cannot be undone.",
                            tone = Tone.Bad,
                            icon = Icons.Outlined.DeleteOutline,
                        )
                        Spacer(Modifier.height(12.dp))
                        Row(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                            GhostButton(
                                text = "Keep key",
                                onClick = { confirmDelete = false },
                                modifier = Modifier.weight(1f),
                            )
                            GhostButton(
                                text = "Delete forever",
                                danger = true,
                                onClick = {
                                    vm.delete()
                                    confirmDelete = false
                                },
                                modifier = Modifier.weight(1f),
                            )
                        }
                    }
                }
            }

            is KeyState.Failed -> {
                Section("01", "Device key") {
                    Verdict(title = "key error", detail = s.message, tone = Tone.Bad)
                    Spacer(Modifier.height(12.dp))
                    PrimaryButton(text = "Retry", onClick = vm::generate, enabled = !busy)
                }
            }
        }

        if (busy) BusyRow("working")

        // Onboarding hint for the stamp screen.
        Section("04", "How signing fits") {
            MonoNote(
                "STAMP builds a payload (owner, website, handles, message), signs it with " +
                    "the private key and hides it in the image's luma. SCAN recovers the " +
                    "bytes, then verifies the signature with the embedded public key — no " +
                    "server, no lookup table. The key id ties a stamp to this device.",
            )
        }
    }
}

@Composable
private fun BusyRow(step: String) {
    Row(
        modifier = Modifier.fillMaxWidth(),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        CircularProgressIndicator(
            modifier = Modifier.size(16.dp),
            strokeWidth = 2.dp,
            color = MaterialTheme.colorScheme.primary,
        )
        Spacer(Modifier.width(10.dp))
        Text(step.uppercase() + " …", style = MonoLabel,
            color = MaterialTheme.colorScheme.onSurfaceVariant)
    }
}
