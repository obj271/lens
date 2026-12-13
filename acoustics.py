"""Airborne Fresnel zone plate. Distances in mm, frequencies in kHz.

We use exp(-i omega t) and propagate complex pressure with the first
Rayleigh-Sommerfeld integral. No fitted gain or prescribed output focus.
"""

from dataclasses import dataclass

import numpy as np
from scipy.signal import fftconvolve
from scipy.special import j1


def wavelength(khz, temp_c):
    if not (np.isfinite(khz) and np.isfinite(temp_c) and khz > 0 and -20 <= temp_c <= 50):
        raise ValueError("Use a positive frequency and -20 to 50 degrees C")
    return (331.3 + 0.606 * temp_c) / khz


@dataclass(frozen=True)
class Plate:
    """Geometry is fixed at fabrication. Changing the test source leaves it intact."""

    source: float = 400
    focus: float = 150
    zones: int = 9
    frequency: float = 40
    temperature: float = 20
    web: float = 3

    def __post_init__(self):
        if not isinstance(self.zones, int) or self.zones < 3 or self.zones % 2 != 1:
            raise ValueError("Use an odd number of zones >= 3 (last zone open)")
        if (
            not all(np.isfinite([self.source, self.focus, self.web]))
            or min(self.source, self.focus) <= 0
        ):
            raise ValueError("Invalid plate dimensions")
        if self.web < 0 or self.web >= np.sqrt(2) * self.radii[1]:
            raise ValueError("Invalid web width")

    @property
    def radii(self):
        # Solve sqrt(L^2+r^2)+sqrt(F^2+r^2)=S using the factored ellipse formula.
        L, F = self.source, self.focus
        half = wavelength(self.frequency, self.temperature) / 2
        s = L + F + half * np.arange(1, self.zones + 1)
        return np.sqrt((s**2 - (L + F) ** 2) * (s**2 - (L - F) ** 2)) / (2 * s)

    def transmission(self, x, y, control=False):
        """Full central hole and four diagonal constant-width supports outside it."""
        edges = self.radii
        zone = np.searchsorted(edges, np.hypot(x, y))
        if control:
            return zone < self.zones
        on_web = np.abs(np.abs(x) - np.abs(y)) < self.web / np.sqrt(2)
        return (zone == 0) | ((zone < self.zones) & (zone % 2 == 0) & ~on_web)


@dataclass(frozen=True)
class Run:
    source: float = 400
    frequency: float = 40
    temperature: float = 20
    tx: float = 10  # effective diameters, not necessarily housing sizes
    rx: float = 10  # 0 models a point probe

    def __post_init__(self):
        wavelength(self.frequency, self.temperature)
        if (
            not all(np.isfinite([self.tx, self.rx, self.source]))
            or self.source <= 0
            or min(self.tx, self.rx) < 0
        ):
            raise ValueError("Check test distance and transducer diameters")

    @property
    def k(self):
        return 2 * np.pi / wavelength(self.frequency, self.temperature)


def _grid(radius, step):
    n = int(np.ceil(radius / step))
    return np.arange(-n, n + 1) * step


def _coverage(grid, dx, inside, samples=4):
    """Area fraction of an aperture in each cell, with subcell sampling."""
    offsets = ((np.arange(samples) + 0.5) / samples - 0.5) * dx
    result = np.zeros((len(grid), len(grid)))
    for a in offsets:
        for b in offsets:
            result += inside(grid + a, grid[:, None] + b)
    return result / samples**2


def _pupil(plate, run, dx, control):
    g = _grid(plate.radii[-1], dx)
    mask = _coverage(g, dx, lambda x, y: plate.transmission(x, y, control))
    r = np.hypot(g, g[:, None])
    d = np.hypot(run.source, r)
    u = run.k * run.tx / 2 * r / d
    directivity = np.divide(2 * j1(u), u, out=np.ones_like(u), where=u != 0)
    field = mask * directivity * np.exp(1j * run.k * d) / d
    if run.rx > 0:
        # Averaging pressure over the receiver face commutes with propagation.
        # Use linear convolution, including edge spillover. Never average dB.
        h = _grid(run.rx / 2, dx)
        disk = _coverage(h, dx, lambda x, y: x * x + y * y <= (run.rx / 2) ** 2, 8)
        if not disk.any():
            raise ValueError("Receiver too small for grid, reduce dx or set rx=0")
        field = fftconvolve(field, disk / disk.sum(), mode="full")
    return field * dx**2


def _weights(field, dx, offsets, dr):
    """Project the pupil onto separation radii for the radial RS kernel.

    Linear interpolation bins retain complex amplitudes. This avoids a separate
    2-D convolution at every z and does not assume an axisymmetric plate.
    """
    n = field.shape[0] // 2
    g = dx * np.arange(-n, n + 1)
    radii = dr * np.arange(int(np.ceil(np.hypot(n * dx + max(offsets), n * dx) / dr)) + 2)
    weights = np.empty((len(radii), len(offsets)), complex)
    flat = field.ravel()
    for j, x in enumerate(offsets):
        b = (np.hypot(g - x, g[:, None]) / dr).ravel()
        i = b.astype(int)
        fraction = b - i

        def project(v, i=i, fraction=fraction):
            return np.bincount(i, v * (1 - fraction), minlength=len(radii)) + np.bincount(
                i + 1, v * fraction, minlength=len(radii)
            )

        weights[:, j] = project(flat.real) + 1j * project(flat.imag)
    return radii, weights


def pressure(plate, run, z, x=(0,), *, control=False, dx=0.5, dr=0.125):
    """Complex pressure at (x,0,z), shape (len(z),len(x)); control = open disk."""
    x, z = np.atleast_1d(x).astype(float), np.atleast_1d(z).astype(float)
    if (
        not all(a.ndim == 1 and a.size and np.isfinite(a).all() for a in (x, z))
        or min(z) <= 0
        or not (dx > 0 and dr > 0)
    ):
        raise ValueError("Use 1-D finite coordinates, z > 0 and positive grid steps")
    offsets, idx = np.unique(np.abs(x), return_inverse=True)
    radii, weights = _weights(_pupil(plate, run, dx, control), dx, offsets, dr)
    R = np.hypot(z[:, None], radii)
    kernel = (z[:, None] / (2 * np.pi)) * (1 - 1j * run.k * R) * np.exp(1j * run.k * R) / R**3
    return (kernel @ weights)[:, idx]


def db(p, ref):
    """Pressure level difference. Invalid zero references must not become gains."""
    if np.any(np.abs(ref) == 0):
        raise ValueError("Zero reference")
    return 20 * np.log10(np.maximum(np.abs(p) / np.abs(ref), 1e-15))


def half_power(x, p, center=None):
    """First half-power crossings bracketing a peak, interpolated in |p|^2."""
    x = np.asarray(x, float)
    y = np.abs(np.asarray(p)) ** 2
    if x.ndim != 1 or x.shape != y.shape or not np.all(np.diff(x) > 0):
        raise ValueError("Need an increasing coordinate for each pressure")
    i = np.argmax(y) if center is None else center
    if not np.isfinite(y).all() or y[i] <= 0:
        raise ValueError("No usable peak")
    level = y[i] / 2
    below = np.flatnonzero(y <= level)
    if not (np.any(below < i) and np.any(below > i)):
        raise ValueError("Missing half-power crossing: enlarge the scan")

    def crossing(a, b):
        return x[a] + (x[b] - x[a]) * (level - y[a]) / (y[b] - y[a])

    left, right = below[below < i][-1], below[below > i][0]
    return float(crossing(left, left + 1)), float(crossing(right, right - 1))


def main_peak(z, p, focus):
    """First-order focus only. Flag clipped scans instead of reporting an endpoint."""
    region = np.flatnonzero((z >= 0.6 * focus) & (z <= 1.5 * focus))
    if len(region) < 3:
        raise ValueError("Scan does not cover the search window")
    i = np.argmax(np.abs(p[region]))
    if i in (0, len(region) - 1):
        raise ValueError("Peak at search boundary: check geometry or extend the window")
    return int(region[i])
