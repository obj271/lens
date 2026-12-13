"""Animate one physical period using the complex field, on the same linear scale."""

import argparse
from pathlib import Path

import numpy as np
from matplotlib import rc_context
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from PIL import Image

from acoustics import Plate, Run, pressure
from simulate import chinese_font


def animate(target):
    plate, run = Plate(), Run()
    x = np.arange(-38, 38.01, 0.5)
    z = np.arange(60, 260.01, 0.5)
    fields = [pressure(plate, run, z, x, control=c) for c in [False, True]]
    scale = np.max(abs(fields[0]))
    cmap = LinearSegmentedColormap.from_list(
        "wave", ["#52dcff", "#1981b6", "#0b1d33", "#d26036", "#ffe090"]
    )
    font = chinese_font()

    def t(cn, en):
        return cn if font else en

    with rc_context(
        {
            "font.family": font or "DejaVu Sans",
            "font.size": 11,
            "text.color": "#17374b",
            "axes.unicode_minus": False,
            "axes.labelcolor": "#23455c",
            "xtick.color": "#345467",
            "ytick.color": "#345467",
            "axes.edgecolor": "#dee4ea",
        }
    ):
        fig = Figure(figsize=(9.6, 5.0), dpi=100)
        canvas = FigureCanvasAgg(fig)
        fig.text(
            0.05, 0.903, t("声波在板后怎样传播", "Pressure after the plate"), size=19, weight="bold"
        )
        fig.text(
            0.95, 0.916, "40 kHz     /     L = 400 mm     /     T = 25 μs", ha="right", size=12
        )
        images = []
        for j, title in enumerate([t("波带片", "Zone plate"), t("同口径圆孔", "Open aperture")]):
            ax = fig.add_axes([0.075 + j * 0.474, 0.365, 0.405, 0.407])
            im = ax.imshow(
                np.zeros((len(x), len(z))),
                extent=(59.75, 260.25, -38.25, 38.25),
                origin="lower",
                cmap=cmap,
                interpolation="bilinear",
                vmin=-1,
                vmax=1,
                aspect="auto",
            )
            ax.set_title(title, loc="left", weight="bold", pad=9, size=13)
            ax.set(
                xticks=[60, 100, 140, 180, 220, 260],
                yticks=[-30, -15, 0, 15, 30],
                xlabel="z / mm",
                ylabel="x / mm",
            )
            ax.axvline(150, color="white", ls=(0, (3, 4)), alpha=0.72, lw=1)
            images.append(im)
        cax = fig.add_axes([0.075, 0.164, 0.29, 0.024])
        fig.colorbar(im, cax=cax, orientation="horizontal", ticks=[-1, 0, 1])
        fig.text(
            0.399,
            0.157,
            t("相对瞬时声压　/　虚线为设计焦平面", "Relative pressure   /   Design plane dashed"),
            size=11,
        )
        label = fig.text(0.953, 0.155, "", ha="right", weight="bold", color="#06767c", size=12)
        fig.text(
            0.075,
            0.043,
            t(
                "按同一幅值标尺显示接收面平均声压。动画把一个周期放慢至 2.5 秒。",
                "Common scale for disk-averaged pressure. One acoustic cycle is shown in 2.5 s.",
            ),
            color="#526b7c",
            size=10,
        )
        # Give infrequent, high-amplitude wave crests dedicated palette entries.
        # A shared palette also keeps static labels from flickering between frames.
        palette = Image.new("P", (1, 1))
        gradient = cmap(np.linspace(0, 1, 192), bytes=True)[:, :3]
        text = np.linspace([16, 44, 62], [255, 255, 255], 64, dtype=np.uint8)
        palette.putpalette(np.vstack([gradient, text]).ravel().tolist())
        frames = []
        for n in range(25):
            for im, field in zip(images, fields):
                im.set_data((field.T * np.exp(-2j * np.pi * n / 25)).real / scale)
            label.set_text(f"t = {n:02d} μs")
            canvas.draw()
            image = Image.fromarray(np.asarray(canvas.buffer_rgba())).convert("RGB")
            frames.append(image.quantize(palette=palette, dither=Image.Dither.NONE))
    target.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        target, save_all=True, append_images=frames[1:], duration=100, loop=0, disposal=1
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/wave.gif"))
    animate(parser.parse_args().out)
