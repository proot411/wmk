"""Image/video quality metrics: PSNR and SSIM (no external ML deps)."""

from __future__ import annotations

import numpy as np


def psnr(a: np.ndarray, b: np.ndarray, max_val: float = 255.0) -> float:
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    mse = np.mean((a - b) ** 2)
    if mse <= 1e-12:
        return 99.0
    return float(10.0 * np.log10(max_val * max_val / mse))


def _gaussian_kernel(size: int = 11, sigma: float = 1.5) -> np.ndarray:
    ax = np.arange(size) - size // 2
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx**2 + yy**2) / (2.0 * sigma**2))
    return kernel / kernel.sum()


def _filter2d(img: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    import cv2

    return cv2.filter2D(img.astype(np.float64), -1, kernel, borderType=cv2.BORDER_REFLECT)


def ssim(a: np.ndarray, b: np.ndarray, max_val: float = 255.0) -> float:
    """Mean SSIM over channels (window 11, sigma 1.5, as in Wang et al.)."""
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    if a.ndim == 2:
        a = a[:, :, None]
        b = b[:, :, None]
    kernel = _gaussian_kernel()
    C1 = (0.01 * max_val) ** 2
    C2 = (0.03 * max_val) ** 2
    vals = []
    for c in range(a.shape[2]):
        x = a[:, :, c]
        y = b[:, :, c]
        mu_x = _filter2d(x, kernel)
        mu_y = _filter2d(y, kernel)
        mu_x2 = mu_x * mu_x
        mu_y2 = mu_y * mu_y
        mu_xy = mu_x * mu_y
        sig_x = _filter2d(x * x, kernel) - mu_x2
        sig_y = _filter2d(y * y, kernel) - mu_y2
        sig_xy = _filter2d(x * y, kernel) - mu_xy
        num = (2 * mu_xy + C1) * (2 * sig_xy + C2)
        den = (mu_x2 + mu_y2 + C1) * (sig_x + sig_y + C2)
        vals.append(np.mean(num / den))
    return float(np.mean(vals))


def quality_report(original: np.ndarray, modified: np.ndarray) -> dict[str, float]:
    return {"psnr": psnr(original, modified), "ssim": ssim(original, modified)}
