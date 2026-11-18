package com.wmk.studio.ui.components

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.drawBehind
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Shape
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.withStyle
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.wmk.studio.ui.theme.MonoLabel
import com.wmk.studio.ui.theme.PlexMono
import com.wmk.studio.ui.theme.PlexSans

/**
 * Shared vocabulary of the studio: numbered sections, hairline rules,
 * underline fields and mono readouts. Everything is square, flat and
 * deliberately un-cardlike — hierarchy comes from rules and whitespace.
 */

@Composable
fun SectionHeader(number: String, title: String, modifier: Modifier = Modifier) {
    val ruleColor = if (androidx.compose.foundation.isSystemInDarkTheme()) {
        com.wmk.studio.ui.theme.Palette.DarkHairline
    } else {
        com.wmk.studio.ui.theme.Palette.Hairline
    }
    Row(
        modifier = modifier
            .fillMaxWidth()
            .drawBehind {
                val y = size.height - 1.dp.toPx()
                drawLine(
                    color = ruleColor,
                    start = androidx.compose.ui.geometry.Offset(0f, y),
                    end = androidx.compose.ui.geometry.Offset(size.width, y),
                    strokeWidth = 1.dp.toPx(),
                )
            }
            .padding(bottom = 10.dp),
        verticalAlignment = Alignment.Bottom,
    ) {
        Text(
            text = number,
            style = MonoLabel,
            color = MaterialTheme.colorScheme.primary,
        )
        Spacer(Modifier.width(10.dp))
        Text(
            text = title.uppercase(),
            style = MonoLabel,
            color = MaterialTheme.colorScheme.onSurface,
            modifier = Modifier.weight(1f),
        )
    }
}

@Composable
fun LabeledField(
    label: String,
    value: String,
    onValueChange: (String) -> Unit,
    modifier: Modifier = Modifier,
    placeholder: String = "",
    required: Boolean = false,
    singleLine: Boolean = true,
    keyboardType: KeyboardType = KeyboardType.Text,
    imeAction: ImeAction = ImeAction.Next,
    enabled: Boolean = true,
    maxLines: Int = 1,
) {
    Column(modifier = modifier.fillMaxWidth()) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Text(
                text = if (required) "$label *" else label,
                style = MonoLabel,
                color = if (required && value.isBlank()) {
                    MaterialTheme.colorScheme.error
                } else {
                    MaterialTheme.colorScheme.onSurfaceVariant
                },
            )
        }
        Spacer(Modifier.height(6.dp))
        // Colours hoisted out of drawBehind: composable reads are not allowed
        // inside the draw lambda.
        val underlineColor = when {
            !enabled -> Color.Transparent
            value.isBlank() && required -> MaterialTheme.colorScheme.error.copy(alpha = 0.6f)
            else -> MaterialTheme.colorScheme.outline
        }
        Box(
            modifier = Modifier
                .fillMaxWidth()
                .drawBehind {
                    val y = size.height - 1.dp.toPx()
                    drawLine(
                        color = underlineColor,
                        start = androidx.compose.ui.geometry.Offset(0f, y),
                        end = androidx.compose.ui.geometry.Offset(size.width, y),
                        strokeWidth = 1.dp.toPx(),
                    )
                }
                .padding(bottom = 7.dp),
        ) {
            if (value.isEmpty() && placeholder.isNotEmpty()) {
                Text(
                    text = placeholder,
                    style = MaterialTheme.typography.bodyLarge,
                    color = MaterialTheme.colorScheme.onSurfaceVariant.copy(alpha = 0.55f),
                )
            }
            BasicTextField(
                value = value,
                onValueChange = onValueChange,
                enabled = enabled,
                textStyle = MaterialTheme.typography.bodyLarge.copy(
                    color = MaterialTheme.colorScheme.onSurface,
                ),
                cursorBrush = SolidColor(MaterialTheme.colorScheme.primary),
                keyboardOptions = KeyboardOptions(keyboardType = keyboardType, imeAction = imeAction),
                singleLine = singleLine,
                maxLines = maxLines,
                modifier = Modifier.fillMaxWidth(),
            )
        }
    }
}

@Composable
fun PrimaryButton(
    text: String,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
    enabled: Boolean = true,
    icon: ImageVector? = null,
) {
    val bg = if (enabled) MaterialTheme.colorScheme.primary
    else MaterialTheme.colorScheme.onSurface.copy(alpha = 0.08f)
    val fg = if (enabled) MaterialTheme.colorScheme.onPrimary
    else MaterialTheme.colorScheme.onSurfaceVariant
    Row(
        modifier = modifier
            .fillMaxWidth()
            .height(52.dp)
            .background(bg, RoundedCornerShape(3.dp))
            .clickable(enabled = enabled) { onClick() }
            .padding(horizontal = 18.dp),
        horizontalArrangement = Arrangement.Center,
        verticalAlignment = Alignment.CenterVertically,
    ) {
        if (icon != null) {
            Icon(icon, contentDescription = null, tint = fg, modifier = Modifier.size(18.dp))
            Spacer(Modifier.width(10.dp))
        }
        Text(
            text = text.uppercase(),
            style = MaterialTheme.typography.labelLarge,
            color = fg,
        )
    }
}

@Composable
fun GhostButton(
    text: String,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
    enabled: Boolean = true,
    danger: Boolean = false,
    icon: ImageVector? = null,
) {
    val borderColor = if (danger) MaterialTheme.colorScheme.error
    else MaterialTheme.colorScheme.outline
    val fg = if (danger) MaterialTheme.colorScheme.error else MaterialTheme.colorScheme.onSurface
    Row(
        modifier = modifier
            .fillMaxWidth()
            .height(48.dp)
            .border(1.dp, borderColor, RoundedCornerShape(3.dp))
            .clickable(enabled = enabled) { onClick() }
            .padding(horizontal = 16.dp),
        horizontalArrangement = Arrangement.Center,
        verticalAlignment = Alignment.CenterVertically,
    ) {
        if (icon != null) {
            Icon(icon, contentDescription = null, tint = fg, modifier = Modifier.size(17.dp))
            Spacer(Modifier.width(9.dp))
        }
        Text(text = text.uppercase(), style = MaterialTheme.typography.labelLarge, color = fg)
    }
}

/** Mono key/value row with a hairline under it — the report's basic unit. */
@Composable
fun KeyValueRow(
    label: String,
    value: String,
    modifier: Modifier = Modifier,
    valueColor: Color = MaterialTheme.colorScheme.onSurface,
    copyable: Boolean = false,
    onCopy: (() -> Unit)? = null,
) {
    Column(modifier = modifier.fillMaxWidth()) {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(vertical = 9.dp),
            verticalAlignment = Alignment.Top,
        ) {
            Text(
                text = label.uppercase(),
                style = MonoLabel,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
                modifier = Modifier.width(112.dp),
            )
            Text(
                text = value,
                style = com.wmk.studio.ui.theme.MonoValue,
                color = valueColor,
                modifier = Modifier
                    .weight(1f)
                    .then(
                        if (copyable && onCopy != null) {
                            Modifier.clickable { onCopy() }
                        } else {
                            Modifier
                        },
                    ),
            )
        }
        Box(
            Modifier
                .fillMaxWidth()
                .height(1.dp)
                .background(MaterialTheme.colorScheme.outlineVariant),
        )
    }
}

/** Status verdict block: square, left-ruled, no pills. */
@Composable
fun Verdict(
    title: String,
    detail: String,
    tone: Tone,
    modifier: Modifier = Modifier,
    icon: ImageVector? = null,
) {
    val (fg, bg) = when (tone) {
        Tone.Neutral -> MaterialTheme.colorScheme.onSurface to MaterialTheme.colorScheme.surfaceVariant
        Tone.Good -> PaletteColor.verified() to PaletteColor.verifiedSoft()
        Tone.Bad -> PaletteColor.danger() to PaletteColor.dangerSoft()
        Tone.Warn -> PaletteColor.warn() to PaletteColor.warnSoft()
        Tone.Accent -> MaterialTheme.colorScheme.primary to MaterialTheme.colorScheme.primaryContainer
    }
    Row(
        modifier = modifier
            .fillMaxWidth()
            .background(bg)
            .drawBehind {
                drawRect(
                    color = fg,
                    topLeft = androidx.compose.ui.geometry.Offset(0f, 0f),
                    size = androidx.compose.ui.geometry.Size(3.dp.toPx(), size.height),
                )
            }
            .padding(start = 16.dp, end = 14.dp, top = 13.dp, bottom = 13.dp),
        verticalAlignment = Alignment.Top,
    ) {
        if (icon != null) {
            Icon(icon, contentDescription = null, tint = fg, modifier = Modifier.size(18.dp))
            Spacer(Modifier.width(10.dp))
        }
        Column {
            Text(
                text = title.uppercase(),
                style = MonoLabel,
                color = fg,
            )
            Spacer(Modifier.height(4.dp))
            Text(
                text = detail,
                style = MaterialTheme.typography.bodyMedium,
                color = MaterialTheme.colorScheme.onSurface,
            )
        }
    }
}

enum class Tone { Neutral, Good, Bad, Warn, Accent }

/** Small helper so Verdict can resolve palette entries without importing them all. */
private object PaletteColor {
    @Composable fun verified(): Color =
        if (androidx.compose.foundation.isSystemInDarkTheme()) com.wmk.studio.ui.theme.Palette.DarkVerified
        else com.wmk.studio.ui.theme.Palette.Verified

    @Composable fun verifiedSoft(): Color =
        if (androidx.compose.foundation.isSystemInDarkTheme()) com.wmk.studio.ui.theme.Palette.DarkVerifiedSoft
        else com.wmk.studio.ui.theme.Palette.VerifiedSoft

    @Composable fun danger(): Color =
        if (androidx.compose.foundation.isSystemInDarkTheme()) com.wmk.studio.ui.theme.Palette.DarkDanger
        else com.wmk.studio.ui.theme.Palette.Danger

    @Composable fun dangerSoft(): Color =
        if (androidx.compose.foundation.isSystemInDarkTheme()) com.wmk.studio.ui.theme.Palette.DarkDangerSoft
        else com.wmk.studio.ui.theme.Palette.DangerSoft

    @Composable fun warn(): Color =
        if (androidx.compose.foundation.isSystemInDarkTheme()) com.wmk.studio.ui.theme.Palette.DarkWarn
        else com.wmk.studio.ui.theme.Palette.Warn

    @Composable fun warnSoft(): Color =
        if (androidx.compose.foundation.isSystemInDarkTheme()) com.wmk.studio.ui.theme.Palette.DarkWarnSoft
        else com.wmk.studio.ui.theme.Palette.WarnSoft
}

@Composable
fun Section(
    number: String,
    title: String,
    modifier: Modifier = Modifier,
    content: @Composable ColumnScope.() -> Unit,
) {
    Column(modifier = modifier.fillMaxWidth()) {
        SectionHeader(number, title)
        Spacer(Modifier.height(14.dp))
        content()
    }
}

@Composable
fun MonoNote(text: String, modifier: Modifier = Modifier) {
    Text(
        text = text,
        style = MonoLabel.copy(fontSize = 12.sp, letterSpacing = 0.3.sp),
        color = MaterialTheme.colorScheme.onSurfaceVariant,
        modifier = modifier.fillMaxWidth(),
    )
}

@Composable
fun EmptyGlyph(icon: ImageVector, hint: String, modifier: Modifier = Modifier) {
    Column(
        modifier = modifier.fillMaxWidth(),
        horizontalAlignment = Alignment.CenterHorizontally,
    ) {
        Icon(
            icon,
            contentDescription = null,
            tint = MaterialTheme.colorScheme.onSurfaceVariant.copy(alpha = 0.5f),
            modifier = Modifier.size(34.dp),
        )
        Spacer(Modifier.height(12.dp))
        Text(
            text = hint,
            style = MaterialTheme.typography.bodyMedium,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
            textAlign = TextAlign.Center,
        )
    }
}

/** Rich mono line with an emphasized span (used for key ids, counts). */
@Composable
fun EmphLine(prefix: String, emph: String, suffix: String = "") {
    Text(
        buildAnnotatedString {
            append(prefix)
            withStyle(SpanStyle(fontFamily = PlexSans, fontWeight = androidx.compose.ui.text.font.FontWeight.SemiBold)) {
                append(emph)
            }
            append(suffix)
        },
        style = MaterialTheme.typography.bodyMedium,
        color = MaterialTheme.colorScheme.onSurface,
    )
}

/**
 * Human-readable elapsed time: "340 ms", "5.3 s", "2 min 17 s".
 * Raw milliseconds read like instrument telemetry in body copy — keep the
 * precise number for logs, show people a duration.
 */
fun humanMillis(ms: Long): String = when {
    ms < 1_000 -> "$ms ms"
    ms < 60_000 -> String.format(java.util.Locale.US, "%.1f s", ms / 1_000.0)
    else -> {
        val min = ms / 60_000
        val sec = (ms % 60_000) / 1_000
        "$min min $sec s"
    }
}

/** Clickable text-link behaviour without the material ripple blob. */
fun Modifier.clickableNoIndication(onClick: () -> Unit): Modifier =
    this.then(
        Modifier.clickable(
            interactionSource = MutableInteractionSource(),
            indication = null,
            onClick = onClick,
        ),
    )
