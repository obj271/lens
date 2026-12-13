"""Generate the numerical demo, scan tables and graphs without a web server."""

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from matplotlib import font_manager, rc_context
from matplotlib.figure import Figure

from acoustics import Plate, Run, db, half_power, main_peak, pressure


@dataclass
class Scan:
    run: Run
    z: np.ndarray
    x: np.ndarray
    lens: np.ndarray
    hole: np.ndarray
    stats: dict


def simulate(plate, run, dx=0.5):
    """Use a fine independent scan for metrics, a coarser map for display."""
    z = np.arange(60.0, 261.0)
    x = np.arange(-40.0, 40.1, 0.5)
    opts = {"dx": dx, "dr": dx / 4}
    lens, hole = (np.abs(pressure(plate, run, z, x, control=b, **opts)) for b in [False, True])
    fine_z = np.arange(1200, 5201) / 20
    line = np.abs(pressure(plate, run, fine_z, **opts)[:, 0])
    i = main_peak(fine_z, line, plate.focus)
    peak = float(fine_z[i])
    fine_x = np.arange(-200, 201) / 10
    cross = pressure(plate, run, [peak], fine_x, **opts)[0]
    left, right = half_power(fine_x, cross, 200)
    near, far = half_power(fine_z, line, i)
    ref = pressure(plate, run, [peak], control=True, **opts)[0, 0]
    stats = {
        "peak_mm": peak,
        "width_mm": right - left,
        "near_mm": near,
        "far_mm": far,
        "depth_mm": far - near,
        "gain_db": float(db(line[i], ref)),
        "amplitude": float(line[i]),
    }
    return Scan(run, z, x, lens, hole, stats)


def chinese_font():
    available = {f.name for f in font_manager.fontManager.ttflist}
    return next(
        (
            s
            for s in (
                "Microsoft YaHei",
                "PingFang SC",
                "Noto Sans CJK SC",
                "Noto Sans CJK JP",
                "SimHei",
                "WenQuanYi Zen Hei",
            )
            if s in available
        ),
        None,
    )


def figure(scan, output):
    font = chinese_font()

    def label(cn, en):
        return cn if font else en

    with rc_context(
        {
            "font.family": font or "DejaVu Sans",
            "axes.unicode_minus": False,
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#94a5ae",
            "text.color": "#102f45",
            "axes.labelcolor": "#102f45",
            "xtick.color": "#415564",
            "ytick.color": "#415564",
            "axes.titleweight": "bold",
        }
    ):
        fig = Figure(figsize=(12.4, 7.7), dpi=155, facecolor="white")
        z, x, s = scan.z, scan.x, scan.stats
        zp, ref = s["peak_mm"], s["amplitude"]
        center = len(x) // 2
        names = [label("波带片", "Zone plate"), label("同口径圆孔", "Open aperture")]
        colors = ["#007a83", "#c05621"]
        fig.text(
            0.061,
            0.94,
            label("空气超声聚焦实验", "Airborne ultrasound focusing"),
            size=22,
            weight="bold",
        )
        fig.text(
            0.94,
            0.949,
            f"{scan.run.frequency:g} kHz    /    L = {scan.run.source:g} mm    /    "
            f"Rx = {scan.run.rx:g} mm",
            ha="right",
            size=13,
        )
        fig.text(
            0.061,
            0.883,
            label(
                f"模拟主峰 {zp:.1f} mm       横向半功率全宽 {s['width_mm']:.2f} mm       同点声压增益 {s['gain_db']:.2f} dB",
                f"Simulated peak  {zp:.1f} mm       FWHM  {s['width_mm']:.2f} mm       Gain  {s['gain_db']:.2f} dB",
            ),
            size=14,
            color="#006d72",
        )
        for j, field in enumerate([scan.lens, scan.hole]):
            left = 0.072 + 0.451 * j
            ax = fig.add_axes([left, 0.563, 0.376, 0.235])
            ax.set_title(names[j], loc="left", pad=8)
            im = ax.pcolormesh(
                z,
                x,
                db(field.T, ref),
                cmap="inferno",
                vmin=-35,
                vmax=0,
                shading="nearest",
                rasterized=True,
            )
            ax.set(
                xlabel=label("距板距离 z / mm", "z / mm"),
                ylabel="x / mm",
                xlim=(60, 260),
                ylim=(-40, 40),
            )
            ax.set_xticks([60, 100, 140, 180, 220, 260])
            ax.axvline(zp, color="white", ls="--", lw=1)
        fig.colorbar(
            im, cax=fig.add_axes([0.922, 0.563, 0.012, 0.235]), ticks=[-35, -25, -15, -5, 0]
        ).ax.set_title("dB", size=10)
        ax = fig.add_axes([0.072, 0.125, 0.376, 0.27])
        bx = fig.add_axes([0.523, 0.125, 0.41, 0.27])
        ax.set_title(label("轴线上声压幅值", "Axial pressure magnitude"), loc="left", pad=10)
        bx.set_title(
            label("主峰附近的横向剖面", "Transverse profile near focus"), loc="left", pad=10
        )
        ax.axvspan(s["near_mm"], s["far_mm"], fc="#dcefeb")
        bx.axvspan(-s["width_mm"] / 2, s["width_mm"] / 2, fc="#dcefeb")
        for field, color, name in zip([scan.lens, scan.hole], colors, names):
            ax.plot(z, field[:, center] / ref, color=color, lw=2.15, label=name)
            bx.plot(x, field[np.argmin(abs(z - zp))] / ref, color=color, lw=2.15)
        for a in [ax, bx]:
            a.set_axisbelow(True)
            a.grid(axis="y", color="#dbe4ea", lw=0.65)
            a.set_ylim(0, 1.08)
            a.set_ylabel(label("相对声压", "Normalized |p|"))
            a.axhline(1 / np.sqrt(2), color="#5e737e", ls=(0, (4, 3)), lw=1)
        ax.set(xlim=(60, 260), xlabel="z / mm")
        ax.set_xticks([60, 100, 140, 180, 220, 260])
        bx.set(xlim=(-25, 25), xlabel="x / mm")
        ax.legend(frameon=False, loc="upper right", fontsize=9)
        fig.text(
            0.072,
            0.026,
            label(
                "两幅声场图共用同一色标，0 dB 对应波带片轴上主峰。下图虚线为 0.707 倍峰值，浅色区为半功率范围。",
                "Common 0 dB reference: on-axis zone-plate peak. Dashed horizontal lines mark half power.",
            ),
            size=10,
            color="#415564",
        )
        fig.savefig(output)


def save(scans, folder, dx):
    folder.mkdir(parents=True, exist_ok=True)
    metadata = {"plate": asdict(Plate()), "dx_mm": dx, "dr_mm": dx / 4, "predictions": []}
    data = []
    with (folder / "profiles.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["source_mm", "scan", "z_mm", "x_mm", "lens_relative", "hole_relative"])
        for sc in scans:
            metadata["predictions"].append({"run": asdict(sc.run), **sc.stats})
            i = int(np.argmin(abs(sc.z - sc.stats["peak_mm"])))
            c = len(sc.x) // 2
            m = sc.stats["amplitude"]
            for j, z in enumerate(sc.z):
                writer.writerow(
                    [
                        sc.run.source,
                        "axial",
                        z,
                        0,
                        f"{sc.lens[j, c] / m:.7f}",
                        f"{sc.hole[j, c] / m:.7f}",
                    ]
                )
            for j, x in enumerate(sc.x):
                writer.writerow(
                    [
                        sc.run.source,
                        "lateral",
                        sc.z[i],
                        x,
                        f"{sc.lens[i, j] / m:.7f}",
                        f"{sc.hole[i, j] / m:.7f}",
                    ]
                )
            # |p| relative to this source setting's lens peak; x >= 0 by symmetry.
            data.append(
                {
                    "run": asdict(sc.run),
                    "stats": sc.stats,
                    "fields": [np.round(v[:, c:] / m, 6).tolist() for v in [sc.lens, sc.hole]],
                }
            )
    (folder / "predictions.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf8")
    template = Path(__file__).with_name("demo_template.html").read_text(encoding="utf8")
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False)
    (folder / "demo.html").write_text(template.replace("__SCANS__", payload), encoding="utf8")
    figure(scans[0], folder / "focus.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--source", type=float, nargs="+", default=[400, 300, 500], help="test distances in mm"
    )
    ap.add_argument("--khz", type=float, default=40)
    ap.add_argument("--temp", type=float, default=20, help="test temperature in Celsius")
    ap.add_argument("--tx", type=float, default=10, help="effective TX diameter in mm")
    ap.add_argument("--rx", type=float, default=10, help="effective RX diameter in mm, 0 for point")
    ap.add_argument("--dx", type=float, default=0.5, choices=[0.25, 0.5, 1.0])
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args()
    if not (
        all(250 <= v <= 650 for v in args.source)
        and 36 <= args.khz <= 44
        and 0 <= args.tx <= 30
        and 0 <= args.rx <= 20
    ):
        ap.error("Supported demo range: L 250–650 mm, 36–44 kHz, TX 0–30 mm, RX 0–20 mm")
    scans = []
    for L in dict.fromkeys(args.source):
        try:
            sc = simulate(Plate(), Run(L, args.khz, args.temp, args.tx, args.rx), args.dx)
        except ValueError as exc:
            ap.error(f"L={L}: {exc}")
        scans.append(sc)
        s = sc.stats
        print(
            f"L={L:g} mm | peak {s['peak_mm']:.2f} mm | width {s['width_mm']:.2f} mm | "
            f"depth {s['depth_mm']:.2f} mm | gain {s['gain_db']:.2f} dB"
        )
    save(scans, args.out, args.dx)
    print(f"Open {(args.out / 'demo.html').resolve()}")


if __name__ == "__main__":
    main()
