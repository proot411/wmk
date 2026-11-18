package com.wmk.studio

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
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
import androidx.compose.foundation.background
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.BrandingWatermark
import androidx.compose.material.icons.outlined.Key
import androidx.compose.material.icons.outlined.Search
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.lifecycle.viewmodel.compose.viewModel
import com.wmk.studio.feature.camera.CameraCapture
import com.wmk.studio.feature.ink.InkScreen
import com.wmk.studio.feature.keys.KeysScreen
import com.wmk.studio.feature.scan.ScanScreen
import com.wmk.studio.ui.components.clickableNoIndication
import com.wmk.studio.ui.theme.MonoLabel
import com.wmk.studio.ui.theme.WmkTheme
import com.wmk.studio.wm.InkViewModel
import com.wmk.studio.wm.KeysViewModel
import com.wmk.studio.wm.ScanViewModel

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContent {
            WmkTheme {
                StudioApp()
            }
        }
    }
}

private enum class Tab(val label: String, val icon: ImageVector) {
    Stamp("STAMP", Icons.Outlined.BrandingWatermark),
    Scan("SCAN", Icons.Outlined.Search),
    Keys("KEYS", Icons.Outlined.Key),
}

/** Which flow asked for the camera, so the capture lands in the right screen. */
private enum class CameraTarget { Ink, Scan }

@Composable
fun StudioApp() {
    var tab by rememberSaveable { mutableStateOf(Tab.Stamp) }
    var cameraTarget by remember { mutableStateOf<CameraTarget?>(null) }

    val inkVm: InkViewModel = viewModel()
    val scanVm: ScanViewModel = viewModel()
    val keysVm: KeysViewModel = viewModel()

    Box(Modifier.fillMaxSize()) {
        if (cameraTarget != null) {
            CameraCapture(
                onCaptured = { bmp, label ->
                    when (cameraTarget) {
                        CameraTarget.Ink -> inkVm.setSource(bmp, label)
                        CameraTarget.Scan -> scanVm.setSource(bmp, label)
                        null -> Unit
                    }
                    cameraTarget = null
                },
                onClose = { cameraTarget = null },
            )
        } else {
            Column(
                Modifier
                    .fillMaxSize()
                    .background(MaterialTheme.colorScheme.background),
            ) {
                // Wordmark strip
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(start = 20.dp, end = 20.dp, top = 14.dp, bottom = 10.dp),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Text(
                        text = "WMK STUDIO",
                        style = MonoLabel,
                        color = MaterialTheme.colorScheme.onSurface,
                    )
                    Spacer(Modifier.weight(1f))
                    Text(
                        text = "OFFLINE · SPEC V1",
                        style = MonoLabel,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }

                val modifier = Modifier.weight(1f)
                when (tab) {
                    Tab.Stamp -> InkScreen(
                        vm = inkVm,
                        onOpenCamera = { cameraTarget = CameraTarget.Ink },
                        modifier = modifier,
                    )
                    Tab.Scan -> ScanScreen(
                        vm = scanVm,
                        onOpenCamera = { cameraTarget = CameraTarget.Scan },
                        modifier = modifier,
                    )
                    Tab.Keys -> KeysScreen(vm = keysVm, modifier = modifier)
                }

                BottomNav(current = tab) { tab = it }
            }
        }
    }
}

@Composable
private fun BottomNav(current: Tab, onSelect: (Tab) -> Unit) {
    val rule = MaterialTheme.colorScheme.outlineVariant
    Column(Modifier.fillMaxWidth().background(MaterialTheme.colorScheme.surface)) {
        Box(
            Modifier
                .fillMaxWidth()
                .height(1.dp)
                .background(rule),
        )
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .height(62.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Tab.entries.forEach { t ->
                val active = t == current
                val tint = if (active) MaterialTheme.colorScheme.primary
                else MaterialTheme.colorScheme.onSurfaceVariant
                Column(
                    modifier = Modifier
                        .weight(1f)
                        .fillMaxSize()
                        .clickableNoIndication { onSelect(t) },
                    horizontalAlignment = Alignment.CenterHorizontally,
                    verticalArrangement = Arrangement.Center,
                ) {
                    Icon(
                        t.icon,
                        contentDescription = t.label.lowercase(),
                        tint = tint,
                        modifier = Modifier.size(21.dp),
                    )
                    Spacer(Modifier.height(5.dp))
                    Text(
                        text = t.label,
                        style = MonoLabel.copy(textAlign = TextAlign.Center),
                        color = tint,
                    )
                }
            }
        }
    }
}
