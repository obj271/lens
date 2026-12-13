import csv
import itertools
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose
from scipy.integrate import quad

from acoustics import Plate, Run, half_power, pressure, wavelength
from analyze import evaluate, read, template
from fabrication import svg


class ModelTests(unittest.TestCase):
    def test_finite_distance_design(self):
        p = Plate()
        r = p.radii
        path = np.hypot(r, p.source) + np.hypot(r, p.focus) - p.source - p.focus
        assert_allclose(path, np.arange(1, 10) * wavelength(40, 20) / 2, atol=1e-10)
        self.assertAlmostEqual(r[-1], 94.94182, places=4)

    def test_mask_and_cut(self):
        p = Plate()
        self.assertTrue(p.transmission(0, 0))
        self.assertFalse(p.transmission(35, 0))
        self.assertFalse(p.transmission(34, 34))
        self.assertTrue(p.transmission(48, 0))
        self.assertTrue(p.transmission(34, 34, control=True))
        self.assertFalse(p.transmission(100, 0))
        for control, n in [(True, 1), (False, 17)]:
            root = ET.fromstring(svg(p, control))
            self.assertEqual(len(root[0]), n)
            self.assertEqual(root.attrib["width"], "240mm")

    def test_independent_polar_integral(self):
        # The azimuth of each web subtends 2 asin(web/(2r)) at radius r.
        # Point source and point receiver allow a 1-D integral independent of the grid.
        p = Plate()
        run = Run(tx=0, rx=0)
        for ctrl in (True, False):

            def integrand(r, ctrl=ctrl):
                d, R = np.hypot(r, run.source), np.hypot(r, 150)
                angle = 2 * np.pi
                if not ctrl and r > p.radii[0]:
                    angle -= 8 * np.arcsin(p.web / (2 * r))
                return (
                    angle
                    * r
                    * np.exp(1j * run.k * (d + R))
                    / d
                    * 150
                    / (2 * np.pi)
                    * (1 - 1j * run.k * R)
                    / R**3
                )

            edges = [0, *p.radii]
            exact = sum(
                quad(integrand, a, b, complex_func=True, epsabs=1e-11)[0]
                for j, (a, b) in enumerate(itertools.pairwise(edges))
                if ctrl or j % 2 == 0
            )
            actual = pressure(p, run, [150], control=ctrl)[0, 0]
            self.assertLess(abs(actual / exact - 1), 0.01)

    def test_focusing_moves_with_source(self):
        p = Plate()
        z = np.arange(90.0, 226.0)
        for L, expected in [(300, 176), (400, 151), (500, 139)]:
            a = pressure(p, Run(L), z)[:, 0]
            self.assertLessEqual(abs(z[abs(a).argmax()] - expected), 1)
        x = np.arange(-15.0, 16.0)
        q = pressure(p, Run(), [151], x)[0]
        assert_allclose(q, q[::-1])
        left, right = half_power(x, q)
        self.assertAlmostEqual(right - left, 8.83, delta=0.1)

    def test_threshold_and_invalid_inputs(self):
        assert_allclose(half_power([-2, 0, 2], [0, 1, 0]), [-1, 1])
        for v in ([1, 1, 1], [0, 0, 0], [1, 0, 0]):
            with self.assertRaises(ValueError):
                half_power([-1, 0, 1], v)
        with self.assertRaises(ValueError):
            Run(rx=-1)
        with self.assertRaises(ValueError):
            Plate(zones=8)


class ExperimentTests(unittest.TestCase):
    def test_empty_sheet_is_never_evidence(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "sheet.csv"
            template(path)
            with self.assertRaises(ValueError):
                read(path)
            with self.assertRaises(FileExistsError):
                template(path)

    def test_synthetic_measurements(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "sheet.csv"
            template(path)
            with path.open(encoding="utf-8-sig") as f:
                rows = list(csv.DictReader(f))
            for row in rows:
                if (row["L_mm"], row["repeat"]) != ("400", "1"):
                    continue
                if row["scan"] == "x":
                    row["z_mm"] = "151"
                u = float(row["x_mm"]) / 5
                v = (float(row["z_mm"]) - 151) / 20
                norm = 2 ** (-(u * u + v * v) / 2) if row["plate"] == "lens" else 0.25
                row.update(tx_V=2, rx_mV=100 * norm, noise_mV=0.01)
            with path.open("w", newline="", encoding="utf8") as f:
                w = csv.DictWriter(f, fieldnames=rows[0].keys())
                w.writeheader()
                w.writerows(rows)
            group = read(path)[400, 1]
            result = evaluate(group)
            self.assertEqual(result["peak_mm"], 151)
            self.assertAlmostEqual(result["width_mm"], 10)
            self.assertAlmostEqual(result["depth_mm"], 40, delta=0.2)
            self.assertAlmostEqual(result["gain_db"], 12.0412, places=3)
            group["z", "hole", 151, 0] = (12, 2)
            with self.assertRaisesRegex(ValueError, "noise"):
                evaluate(group)


if __name__ == "__main__":
    unittest.main()
