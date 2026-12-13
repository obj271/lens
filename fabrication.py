"""Write full-scale internal contours for two 240 mm square stock sheets."""

import csv
from math import asin, cos, pi, sin
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.patches import Circle, Polygon

from acoustics import Plate


def opening(a, b, width, angle):
    """Inner and outer arcs of an open sector. Diagonal webs have straight sides."""
    arcs = []
    for radius, direction in [(a, 1), (b, -1)]:
        half = (pi / 4 - asin(width / (2 * radius))) * direction
        arcs.append((radius, angle - half, angle + half))
    return arcs


def svg_arc(arc):
    r, start, stop = arc

    def xy(t):
        return f"{120 + r * cos(t):.6f},{120 + r * sin(t):.6f}"

    return f"{xy(start)} A {r:.6f},{r:.6f} 0 0 {int(stop > start)} {xy(stop)}"


def contours(plate, control=False):
    if control:
        return []
    return [
        opening(a, b, plate.web, i * pi / 2)
        for a, b in zip(plate.radii[1::2], plate.radii[2::2])
        for i in range(4)
    ]


def svg(plate, control=False):
    r = plate.radii[-1 if control else 0]
    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="240mm" height="240mm" viewBox="0 0 240 240">',
        '<g fill="none" stroke="#ff0000" stroke-width="0.05">',
        f'<circle cx="120" cy="120" r="{r:.6f}"/>',
    ]
    for inside, outside in contours(plate, control):
        lines.append(f'<path d="M {svg_arc(inside)} L {svg_arc(outside)} Z"/>')
    return "\n".join(lines + ["</g>", "</svg>", ""])


def paper(plate, filename):
    with PdfPages(
        filename, metadata={"Title": "Fresnel zone plate | Full scale", "CreationDate": None}
    ) as pdf:
        for control, name in enumerate(["Fresnel zone plate", "Open aperture"]):
            fig = Figure(figsize=(210 / 25.4, 297 / 25.4))
            ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 210), ylim=(0, 297))
            ax.set_axis_off()
            ax.text(12, 277, f"{control + 1}   /   {name}", fontsize=19, weight="bold")
            ax.text(12, 266, "A4     |     Print at 100%     |     Do not fit to page", fontsize=11)
            ax.text(
                12,
                257,
                f"Cut out the white regions inside the disk.     Diameter {2 * plate.radii[-1]:.2f} mm",
                fontsize=10,
            )
            # Pale fill is retained stock. Draw cut paths once, without an outer cut.
            if not control:
                ax.add_patch(Circle((105, 150), plate.radii[-1], fc="#c1d1da", ec="none"))
            style = {"fc": "white", "ec": "#142c42", "lw": 0.4}
            ax.add_patch(Circle((105, 150), plate.radii[-1 if control else 0], **style))
            for sector in contours(plate, control):
                coords = []
                for radius, start, end in sector:
                    t = np.linspace(start, end, 200)
                    coords.append(
                        np.column_stack((105 + radius * np.cos(t), 150 + radius * np.sin(t)))
                    )
                ax.add_patch(Polygon(np.vstack(coords), closed=True, **style))
            ax.plot([55, 155], [37, 37], color="black", lw=0.65)
            for i in range(11):
                ax.plot(
                    [55 + i * 10] * 2, [37, 40 if i in (0, 10) else 38.5], color="black", lw=0.65
                )
            ax.text(
                105, 30, "100 mm   /   Check this length before cutting", ha="center", fontsize=10
            )
            ax.text(
                105,
                17,
                "Align the disk with the center of 240 × 240 mm stock. Keep all material outside the disk.",
                ha="center",
                fontsize=9,
            )
            pdf.savefig(fig)


def export(plate, folder):
    if plate.radii[-1] > 96 or plate.web <= 0:
        raise ValueError("A4 template requires a radius <= 96 mm and nonzero supports")
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    for name in ("plate", "control"):
        (folder / f"{name}.svg").write_text(svg(plate, name == "control"), encoding="utf8")
    with (folder / "zones.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["zone", "inner_mm", "outer_mm", "width_mm", "action"])
        for i, (a, b) in enumerate(zip([0, *plate.radii], plate.radii), 1):
            w.writerow(
                [
                    i,
                    f"{a:.4f}",
                    f"{b:.4f}",
                    f"{b - a:.4f}",
                    "cut disk" if i == 1 else ("keep" if i % 2 == 0 else "cut four sectors"),
                ]
            )
    paper(plate, folder / "template-A4.pdf")


if __name__ == "__main__":
    export(Plate(), "fabrication")
