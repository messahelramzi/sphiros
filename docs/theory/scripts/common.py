"""Shared by the theory manual's figure scripts: the style, and where and how the files are written.

Run a script from anywhere with a Python that has numpy and matplotlib. The outputs are committed, as
the docs build does not make them. Stills are vector (SVG for HTML, PDF for LaTeX); an animation is an
MP4, for HTML only, and needs an ffmpeg with libx264, on the PATH or named by FFMPEG. Its frames are
rasterised, which the Spack matplotlib 3.11 cannot do ("raster overflow" on any text): use another one,
such as conda-forge's (conda create -p <dir> -c conda-forge matplotlib ffmpeg).
"""

import os
import subprocess
from pathlib import Path

from matplotlib.font_manager import get_font_names

DOCS = Path(__file__).resolve().parents[2]
FIGURES = DOCS / "theory" / "figures"
STATIC = DOCS / "_static"

# Inter when it is installed, else the closest one found: matplotlib's own DejaVu Sans at worst.
FONT = next(f for f in ("Inter", "Noto Sans", "DejaVu Sans") if f in get_font_names())
# The fixed hash salt (and no date, below) makes a rerun write the same bytes.
STYLE = {"font.family": FONT, "mathtext.fontset": "cm", "svg.fonttype": "path", "svg.hashsalt": "sphiros"}


def save_still(fig, name):
    """Writes figures/<name>.svg and .pdf."""
    fig.savefig(FIGURES / f"{name}.svg", metadata={"Date": None})
    fig.savefig(FIGURES / f"{name}.pdf", metadata={"CreationDate": None})


def save_video(fig, draw, seconds, fps, name):
    """Writes _static/<name>.mp4: draw(t) redraws fig at each frame's time t."""
    video = STATIC / f"{name}.mp4"
    partial = video.with_suffix(".partial.mp4")  # an interrupted run leaves the committed video alone
    w, h = fig.canvas.get_width_height()
    encoder = subprocess.Popen(
        [
            os.environ.get("FFMPEG", "ffmpeg"),
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgba",
            "-s",
            f"{w}x{h}",
            "-r",
            str(fps),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(partial),
        ],
        stdin=subprocess.PIPE,
    )
    for n in range(round(seconds * fps)):
        draw(n / fps)
        fig.canvas.draw()
        encoder.stdin.write(fig.canvas.buffer_rgba())
    encoder.stdin.close()
    if encoder.wait():
        raise SystemExit("ffmpeg failed")
    partial.replace(video)
