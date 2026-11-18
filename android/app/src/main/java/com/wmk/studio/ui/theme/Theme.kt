package com.wmk.studio.ui.theme

import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Shapes
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.ui.unit.dp

private val LightScheme = lightColorScheme(
    primary = Palette.Accent,
    onPrimary = Palette.Paper,
    primaryContainer = Palette.AccentSoft,
    onPrimaryContainer = Palette.Accent,
    secondary = Palette.Ink,
    onSecondary = Palette.Paper,
    background = Palette.Paper,
    onBackground = Palette.Ink,
    surface = Palette.Paper,
    onSurface = Palette.Ink,
    surfaceVariant = Palette.PaperSunken,
    onSurfaceVariant = Palette.InkMuted,
    outline = Palette.Hairline,
    outlineVariant = Palette.Hairline,
    error = Palette.Danger,
    onError = Palette.Paper,
)

private val DarkScheme = darkColorScheme(
    primary = Palette.DarkAccent,
    onPrimary = Palette.DarkPaper,
    primaryContainer = Palette.DarkAccentSoft,
    onPrimaryContainer = Palette.DarkAccent,
    secondary = Palette.DarkInk,
    onSecondary = Palette.DarkPaper,
    background = Palette.DarkPaper,
    onBackground = Palette.DarkInk,
    surface = Palette.DarkPaper,
    onSurface = Palette.DarkInk,
    surfaceVariant = Palette.DarkSurface,
    onSurfaceVariant = Palette.DarkInkMuted,
    outline = Palette.DarkHairline,
    outlineVariant = Palette.DarkHairline,
    error = Palette.DarkDanger,
    onError = Palette.DarkPaper,
)

/** Square-ish shapes on purpose: this is a spec sheet, not a bubble deck. */
private val WmkShapes = Shapes(
    extraSmall = RoundedCornerShape(2.dp),
    small = RoundedCornerShape(3.dp),
    medium = RoundedCornerShape(4.dp),
    large = RoundedCornerShape(4.dp),
    extraLarge = RoundedCornerShape(4.dp),
)

@Composable
fun WmkTheme(darkTheme: Boolean = isSystemInDarkTheme(), content: @Composable () -> Unit) {
    MaterialTheme(
        colorScheme = if (darkTheme) DarkScheme else LightScheme,
        typography = WmkTypography,
        shapes = WmkShapes,
        content = content,
    )
}
