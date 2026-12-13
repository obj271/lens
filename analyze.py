"""Create a blank bench sheet or evaluate matched, measured voltage scans."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from acoustics import db, half_power, main_peak

FIELDS = (
    "L_mm",
    "repeat",
    "scan",
    "plate",
    "z_mm",
    "x_mm",
    "rx_mV",
    "tx_V",
    "noise_mV",
    "temp_C",
    "khz",
    "notes",
)


def template(filename):
    """Use exclusive creation so a filled-in sheet cannot be overwritten."""
    Path(filename).parent.mkdir(parents=True, exist_ok=True)
    with Path(filename).open("x", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(FIELDS)
        for L, target, repeats in [(400, 151, 3), (300, 176, 1), (500, 139, 1)]:
            coarse = list(range(90, 226, 5))
            fine = sorted(set(range(target - 12, target + 13, 2)) - set(coarse))
            for rep in range(1, repeats + 1):
                boards = ["lens", "hole"] if rep != 2 else ["hole", "lens"]
                for positions in (coarse, fine):
                    for board in boards:
                        for z in positions:
                            w.writerow([L, rep, "z", board, z, 0] + [""] * 6)
                if L == 400:
                    for board in boards:
                        for x in range(-20, 21):
                            w.writerow([L, rep, "x", board, "", x] + [""] * 6)


def read(filename):
    groups = defaultdict(dict)
    with Path(filename).open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not set(FIELDS[:9]).issubset(reader.fieldnames or []):
            raise ValueError("Use the measurement template column names")
        for line, r in enumerate(reader, 2):
            if not any(r[k] for k in ("rx_mV", "tx_V", "noise_mV")):
                continue
            try:
                L, rep = float(r["L_mm"]), int(r["repeat"])
                x, z = float(r["x_mm"]), float(r["z_mm"])
                v, t, n = (float(r[k]) for k in ("rx_mV", "tx_V", "noise_mV"))
                a, b = r["scan"], r["plate"]
                if not np.isfinite([L, x, z, v, t, n]).all() or min(L, rep, z, v, t, n) <= 0:
                    raise ValueError(
                        "Need finite readings and positive distances, voltages and noise"
                    )
                if a not in ("x", "z") or b not in ("lens", "hole") or (a == "z" and x != 0):
                    raise ValueError("Check scan, plate and axial coordinates")
                group = groups[L, rep]
                key = (a, b, z, x)
                if key in group:
                    raise ValueError("Duplicate position; use one averaged value or a new repeat")
                group[key] = (v / t, v / n)
            except (ValueError, TypeError) as err:
                raise ValueError(f"Row {line}: {err}") from err
    if not groups:
        raise ValueError("No readings yet. Blank template rows are ignored.")
    return groups


def evaluate(group):
    """Estimate peak from pressure, never by maximizing a ratio near a null."""

    def trace(axis, board):
        data = sorted(
            (z if a == "z" else x, value, snr)
            for (a, b, z, x), (value, snr) in group.items()
            if (a, b) == (axis, board)
        )
        if len(data) < 3:
            raise ValueError(f"Too few {axis} readings for {board}")
        return np.array(data).T

    def check(snr, purpose):
        if snr < 10:
            raise ValueError(f"{purpose}: less than 20 dB above noise; remeasure")

    z, p, snr = trace("z", "lens")
    i = main_peak(z, p, 150)
    check(snr[i], "peak")
    pos = z[i]
    ctrl = group.get(("z", "hole", pos, 0))
    if ctrl is None:
        raise ValueError(f"Missing circular control at z={pos:g} mm")
    check(ctrl[1], "control")
    near, far = half_power(z, p, i)

    # Check the samples on both sides of each half-power crossing.
    def validate_edges(t, ratio, edges):
        for edge in edges:
            k = np.searchsorted(t, edge)
            check(min(ratio[max(0, k - 1) : k + 1]), "half-power crossing")

    validate_edges(z, snr, (near, far))
    result = {"peak_mm": pos, "gain_db": float(db(p[i], ctrl[0])), "depth_mm": far - near}
    planes = {z for a, b, z, x in group if a == "x"}
    if planes:
        if planes != {pos}:
            raise ValueError(f"Use measured peak z={pos:g} mm for the transverse scan")
        x, q, ratio = trace("x", "lens")
        j = q.argmax()
        if abs(x[j]) > 2:
            raise ValueError("Lateral peak >2 mm off-axis; check alignment")
        check(ratio[j], "lateral peak")
        left, right = half_power(x, q)
        validate_edges(x, ratio, (left, right))
        result.update(center_mm=x[j], width_mm=right - left)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("csv_file", type=Path)
    ap.add_argument("--blank", action="store_true", help="create a new sheet instead of reading")
    args = ap.parse_args()
    try:
        if args.blank:
            template(args.csv_file)
            return
        groups = read(args.csv_file)
        samples = defaultdict(list)
        for (L, rep), group in sorted(groups.items()):
            try:
                result = evaluate(group)
            except ValueError as err:
                raise ValueError(f"L={L:g}, repeat {rep}: {err}") from err
            print(f"L={L:g}, repeat {rep}  " + "  ".join(f"{k}={v:.2f}" for k, v in result.items()))
            for k, v in result.items():
                samples[L, k].append(v)
        for (L, k), vals in samples.items():
            if len(vals) > 1:
                print(
                    f"L={L:g}  {k}  n={len(vals)}  mean={np.mean(vals):.2f}  "
                    f"s={np.std(vals, ddof=1):.2f}  u_A={np.std(vals, ddof=1) / np.sqrt(len(vals)):.2f}"
                )
    except (ValueError, OSError) as err:
        ap.error(str(err))


if __name__ == "__main__":
    main()
