package com.wmk.studio.feature.camera

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.Camera
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageCapture
import androidx.camera.core.ImageCaptureException
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.compose.foundation.background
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
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.Close
import androidx.compose.material.icons.outlined.FlashOff
import androidx.compose.material.icons.outlined.FlashOn
import androidx.compose.material.icons.outlined.PhotoCamera
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.lifecycle.compose.LocalLifecycleOwner
import androidx.core.content.ContextCompat
import com.wmk.studio.ui.components.GhostButton
import com.wmk.studio.ui.components.PrimaryButton
import com.wmk.studio.ui.components.Tone
import com.wmk.studio.ui.components.Verdict
import com.wmk.studio.ui.theme.MonoLabel
import java.io.File
import java.util.concurrent.Executors

/**
 * Full-screen CameraX capture used by both flows.
 *
 * On success the compressed JPEG file path is handed back; the caller
 * decodes, orients and caps it through [com.wmk.studio.data.ImageCodec].
 */
@Composable
fun CameraCapture(
    onCaptured: (Bitmap, String) -> Unit,
    onClose: () -> Unit,
) {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current

    var hasPermission by remember {
        mutableStateOf(
            ContextCompat.checkSelfPermission(context, Manifest.permission.CAMERA) ==
                PackageManager.PERMISSION_GRANTED,
        )
    }
    var flashOn by remember { mutableStateOf(false) }
    var capturing by remember { mutableStateOf(false) }
    var error by remember { mutableStateOf<String?>(null) }

    val permissionLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.RequestPermission(),
    ) { granted -> hasPermission = granted }

    LaunchedEffect(Unit) {
        if (!hasPermission) permissionLauncher.launch(Manifest.permission.CAMERA)
    }

    val previewView = remember {
        PreviewView(context).apply {
            scaleType = PreviewView.ScaleType.FILL_CENTER
        }
    }
    val imageCapture = remember {
        ImageCapture.Builder()
            .setCaptureMode(ImageCapture.CAPTURE_MODE_MAXIMIZE_QUALITY)
            .build()
    }
    var bound by remember { mutableStateOf(false) }
    var boundCamera by remember { mutableStateOf<Camera?>(null) }

    DisposableEffect(Unit) {
        val future = ProcessCameraProvider.getInstance(context)
        future.addListener({
            try {
                val provider = future.get()
                val preview = Preview.Builder().build().also {
                    it.setSurfaceProvider(previewView.surfaceProvider)
                }
                provider.unbindAll()
                boundCamera = provider.bindToLifecycle(
                    lifecycleOwner,
                    CameraSelector.DEFAULT_BACK_CAMERA,
                    preview,
                    imageCapture,
                )
                bound = true
            } catch (e: Exception) {
                error = "Camera unavailable: ${e.javaClass.simpleName}"
            }
        }, ContextCompat.getMainExecutor(context))

        onDispose {
            runCatching { future.get().unbindAll() }
        }
    }

    LaunchedEffect(flashOn, bound) {
        if (bound) runCatching { boundCamera?.cameraControl?.enableTorch(flashOn) }
    }

    fun shoot() {
        if (capturing) return
        capturing = true
        error = null
        val file = File(context.cacheDir, "wmk_shot_${System.currentTimeMillis()}.jpg")
        val options = ImageCapture.OutputFileOptions.Builder(file).build()
        imageCapture.takePicture(
            options,
            Executors.newSingleThreadExecutor(),
            object : ImageCapture.OnImageSavedCallback {
                override fun onImageSaved(result: ImageCapture.OutputFileResults) {
                    val bmp = decodeCapped(file.absolutePath)
                    if (bmp == null) {
                        error = "Could not decode the capture."
                        capturing = false
                    } else {
                        onCaptured(bmp, file.name)
                    }
                }

                override fun onError(exception: ImageCaptureException) {
                    error = "Capture failed: ${exception.message ?: exception.imageCaptureError}"
                    capturing = false
                }
            },
        )
    }

    Box(Modifier.fillMaxSize().background(Color.Black)) {
        if (hasPermission) {
            AndroidView(
                factory = { previewView },
                modifier = Modifier.fillMaxSize(),
            )
        } else {
            Column(
                modifier = Modifier
                    .fillMaxSize()
                    .padding(24.dp),
                verticalArrangement = Arrangement.Center,
                horizontalAlignment = Alignment.CenterHorizontally,
            ) {
                Verdict(
                    title = "camera permission needed",
                    detail = "Grant camera access to shoot a photo, or close this and pick " +
                        "one from the gallery instead.",
                    tone = Tone.Warn,
                )
                Spacer(Modifier.height(16.dp))
                PrimaryButton(
                    text = "Grant permission",
                    onClick = { permissionLauncher.launch(Manifest.permission.CAMERA) },
                )
                Spacer(Modifier.height(10.dp))
                GhostButton(text = "Use gallery instead", onClick = onClose)
            }
        }

        // Top chrome
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 8.dp, vertical = 6.dp)
                .align(Alignment.TopCenter),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            IconButton(onClick = onClose) {
                Icon(Icons.Outlined.Close, contentDescription = "Close camera", tint = Color.White)
            }
            Text(
                text = "SHOOT · OFFLINE",
                style = MonoLabel,
                color = Color.White.copy(alpha = 0.85f),
                modifier = Modifier.weight(1f),
                textAlign = TextAlign.Center,
            )
            IconButton(onClick = { flashOn = !flashOn }) {
                Icon(
                    if (flashOn) Icons.Outlined.FlashOn else Icons.Outlined.FlashOff,
                    contentDescription = if (flashOn) "Torch on" else "Torch off",
                    tint = Color.White,
                )
            }
        }

        // Bottom shutter
        Column(
            modifier = Modifier
                .align(Alignment.BottomCenter)
                .fillMaxWidth()
                .padding(bottom = 36.dp),
            horizontalAlignment = Alignment.CenterHorizontally,
        ) {
            if (error != null) {
                Text(
                    text = error!!,
                    color = Color.White,
                    style = MaterialTheme.typography.bodySmall,
                    textAlign = TextAlign.Center,
                    modifier = Modifier
                        .padding(horizontal = 32.dp, vertical = 8.dp)
                        .background(Color.Black.copy(alpha = 0.55f))
                        .padding(horizontal = 12.dp, vertical = 6.dp),
                )
                Spacer(Modifier.height(8.dp))
            }
            if (bound && hasPermission) {
                IconButton(
                    onClick = ::shoot,
                    enabled = !capturing,
                    modifier = Modifier
                        .size(76.dp)
                        .background(Color.White.copy(alpha = 0.25f), CircleShape),
                ) {
                    Box(
                        Modifier
                            .size(62.dp)
                            .background(if (capturing) Color.LightGray else Color.White, CircleShape),
                    )
                }
                Spacer(Modifier.height(10.dp))
                Text(
                    text = if (capturing) "CAPTURING…" else "TAP TO CAPTURE",
                    style = MonoLabel,
                    color = Color.White.copy(alpha = 0.8f),
                )
            } else if (hasPermission) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    androidx.compose.material3.CircularProgressIndicator(
                        modifier = Modifier.size(16.dp),
                        strokeWidth = 2.dp,
                        color = Color.White,
                    )
                    Spacer(Modifier.width(10.dp))
                    Text("STARTING CAMERA…", style = MonoLabel, color = Color.White)
                }
            }
        }
    }
}

/** Decode a camera JPEG with the same cap as gallery loads. */
private fun decodeCapped(path: String): Bitmap? = try {
    com.wmk.studio.data.ImageCodec.loadFile(path)
} catch (_: Exception) {
    null
} catch (_: OutOfMemoryError) {
    null
}
