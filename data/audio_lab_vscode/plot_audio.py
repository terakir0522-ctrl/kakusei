"""WAVのスペクトログラムと、同じ時間軸の0.5秒判定をPNGに保存する。"""
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, MaxNLocator, NullLocator
from scipy.fft import rfft

from predict import CHUNK, FRAME, HOP, RATE, WINDOW


COLORS = ("#dce2e7", "#6483a2", "#087e71")  # 判定外、プロペラのみ、両方
FONT_CHOICES = ("Yu Gothic", "Meiryo", "Hiragino Sans", "Noto Sans CJK JP",
                "IPAexGothic", "MS Gothic")


def spectrogram(audio):
    """片側振幅をdBFSに変換する。長い録音では表示列内の最大振幅を残す。"""
    padded = np.pad(audio, (FRAME // 2, FRAME // 2))
    windows = np.lib.stride_tricks.sliding_window_view(padded, FRAME)
    frames = windows[:len(audio):HOP]
    per_column = max(1, math.ceil(len(frames) / 1400))
    n_columns = math.ceil(len(frames) / per_column)
    amplitudes = np.zeros((n_columns, FRAME // 2 + 1))
    for start in range(0, len(frames), 128):
        block = frames[start:start + 128]
        values = np.abs(rfft(block * WINDOW, axis=1))
        columns = np.arange(start, start + len(block)) // per_column
        np.maximum.at(amplitudes, columns, values)

    amplitudes *= 2 / WINDOW.sum()
    amplitudes[:, [0, -1]] *= 0.5
    level = 20 * np.log10(np.maximum(amplitudes, 1e-12))
    # 各表示列の境界。先端と末端は録音そのものの時刻に合わせる。
    joins = (np.arange(1, n_columns) * per_column - 0.5) * HOP / RATE
    times = np.r_[0, joins, len(audio) / RATE]
    return times, level[:, 1:].T


def draw_band(ax, y, labels, duration):
    ax.broken_barh([(0, duration)], (y - 0.31, 0.62), facecolors=COLORS[0])
    times = np.arange(len(labels) + 1) * (CHUNK / RATE)
    ax.pcolormesh(times, [y - 0.31, y + 0.31], np.array(labels)[None, :],
                  cmap=ListedColormap(COLORS), vmin=-1.5, vmax=1.5, shading="flat")


def save_figure(destination, audio, rows=None, known_labels=None):
    available = {entry.name for entry in font_manager.fontManager.ttflist}
    font = next((name for name in FONT_CHOICES if name in available), None)

    def caption(japanese, english):
        return japanese if font else english

    duration = len(audio) / RATE
    times, levels = spectrogram(audio)
    has_prediction = rows is not None
    with plt.rc_context({"font.family": font or "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.labelcolor": "#243447", "xtick.color": "#243447",
                         "ytick.color": "#243447"}):
        fig = plt.figure(figsize=(9.2, 5.4 if has_prediction else 4.5), layout="constrained")
        grid = fig.add_gridspec(3 if has_prediction else 1, 2, width_ratios=(1, .027),
                                height_ratios=(4.4, 1.1, .28) if has_prediction else (1,))
        ax = fig.add_subplot(grid[0, 0])
        frequency_edges = (np.arange(1, FRAME // 2 + 2) - 0.5) * RATE / FRAME
        frequency_edges[-1] = RATE / 2
        field = ax.pcolormesh(times, frequency_edges, levels, cmap="inferno",
                              vmin=-80, vmax=0, shading="flat", rasterized=True)
        title = caption("音声のスペクトログラム", "Audio spectrogram")
        if known_labels is not None:
            title = caption("プロペラ音にエンジン音が重なる区間", "When the engine joins the propellers")
        ax.set_title(title, loc="left", fontsize=17, fontweight="bold", color="#16283b", pad=12)
        ax.set_yscale("log")
        ticks = [30, 60, 125, 250, 500, 1000, 2000, 4000, 8000]
        ax.yaxis.set_major_locator(FixedLocator(ticks))
        ax.set_yticklabels([f"{f:,}" for f in ticks])
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_ylim(30, RATE / 2)
        ax.set_xlim(0, duration)
        ax.set_ylabel(caption("周波数（Hz）", "Frequency (Hz)"))
        ax.xaxis.set_major_locator(MaxNLocator(nbins=8))
        colorbar = fig.colorbar(field, cax=fig.add_subplot(grid[0, 1]), ticks=[-80, -60, -40, -20, 0])
        colorbar.set_label(caption("振幅レベル（dBFS）", "Amplitude (dBFS)"))
        time_axis = ax

        if has_prediction:
            ax.tick_params(axis="x", labelbottom=False)
            band = fig.add_subplot(grid[1, 0], sharex=ax)
            labels = [label for _, label, _ in rows]
            draw_band(band, 0, labels, duration)
            band_ticks = [caption("Pythonの判定", "Prediction")]
            if known_labels is not None:
                draw_band(band, 1, known_labels, duration)
                band_ticks.append(caption("音源の正解", "Ground truth"))
            band.set_yticks(range(len(band_ticks)), band_ticks)
            band.set_ylim(-.48, len(band_ticks) - .52)
            band.spines["left"].set_visible(False)
            band.tick_params(axis="y", length=0)
            band.grid(axis="x", color="white", linewidth=.6, alpha=.55)
            legend = [Patch(facecolor=COLORS[1], label=caption("プロペラのみ", "Propellers only")),
                      Patch(facecolor=COLORS[2], label=caption("エンジン＋プロペラ", "Engine + propellers"))]
            if -1 in labels or len(audio) % CHUNK:
                legend.append(Patch(facecolor=COLORS[0],
                                    label=caption("判定外（無音・端数）", "Unclassified (silence / tail)")))
            legend_ax = fig.add_subplot(grid[2, 0])
            legend_ax.axis("off")
            legend_ax.legend(handles=legend, ncol=len(legend), loc="center", frameon=False)
            time_axis = band

        time_axis.set_xlabel(caption("時間（秒）", "Time (s)"))
        fig.savefig(destination, dpi=170, facecolor="white")
        plt.close(fig)
