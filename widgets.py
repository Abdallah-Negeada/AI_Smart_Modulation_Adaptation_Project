"""
Reusable Tkinter chart widgets used by the main GUI.
"""

from __future__ import annotations

import math
import tkinter as tk
from collections import Counter

import numpy as np

from config import GUI_THEME, MODULATION_SCHEMES


class LineChart(tk.Canvas):
    """Simple canvas-based line chart that supports multiple series."""

    def __init__(self, master, title: str, series: list[tuple[str, str]], log_scale: bool = False, **kwargs):
        kwargs.setdefault("height", 190)
        kwargs.setdefault("bg", GUI_THEME["card"])
        kwargs.setdefault("highlightthickness", 0)
        super().__init__(master, **kwargs)
        self.title = title
        self.series = series
        self.log_scale = log_scale
        self._data = {label: [] for label, _ in series}
        self._footer = ""
        self._y_range = None
        self.bind("<Configure>", lambda _event: self.redraw())

    def set_series(self, data: dict[str, list[float]], y_range=None, footer: str = "") -> None:
        self._data = {label: list(data.get(label, [])) for label, _ in self.series}
        self._footer = footer
        self._y_range = y_range
        self.redraw()

    def _transform_values(self, values: list[float]) -> list[float]:
        if not self.log_scale:
            return values
        return [math.log10(max(value, 1e-12)) for value in values]

    def _format_tick(self, value: float) -> str:
        if self.log_scale:
            return f"1e{value:.0f}"
        if abs(value) >= 100:
            return f"{value:.0f}"
        if abs(value) >= 10:
            return f"{value:.1f}"
        return f"{value:.2f}"

    def redraw(self) -> None:
        self.delete("all")
        width = max(self.winfo_width(), 340)
        height = max(self.winfo_height(), 170)
        left, top, right, bottom = 52, 28, width - 16, height - 28
        self.create_rectangle(1, 1, width - 2, height - 2, outline=GUI_THEME["border"], width=1)
        self.create_text(14, 12, anchor="w", text=self.title, fill=GUI_THEME["text"], font=("Segoe UI", 9, "bold"))

        all_values = []
        for label, _ in self.series:
            all_values.extend(self._data.get(label, []))

        if not all_values:
            self.create_text(
                width / 2,
                height / 2,
                text="Waiting for live data...",
                fill=GUI_THEME["muted"],
                font=("Segoe UI", 9),
            )
            return

        transformed_values = self._transform_values(all_values)
        if self._y_range is not None:
            y_min, y_max = self._y_range
            if self.log_scale:
                y_min = math.log10(max(y_min, 1e-12))
                y_max = math.log10(max(y_max, 1e-12))
        else:
            y_min, y_max = min(transformed_values), max(transformed_values)
            if abs(y_max - y_min) < 1e-9:
                padding = 1.0 if self.log_scale else max(abs(y_max) * 0.1, 1.0)
                y_min -= padding
                y_max += padding
            else:
                padding = (y_max - y_min) * 0.12
                y_min -= padding
                y_max += padding

        plot_width = right - left
        plot_height = bottom - top

        for index in range(5):
            y = top + (plot_height / 4) * index
            value = y_max - ((y - top) / plot_height) * (y_max - y_min)
            self.create_line(left, y, right, y, fill=GUI_THEME["grid"], dash=(2, 3))
            self.create_text(left - 8, y, anchor="e", text=self._format_tick(value), fill=GUI_THEME["muted"], font=("Consolas", 8))

        for index in range(6):
            x = left + (plot_width / 5) * index
            self.create_line(x, top, x, bottom, fill=GUI_THEME["grid"], dash=(2, 3))

        self.create_line(left, top, left, bottom, fill=GUI_THEME["border"], width=1)
        self.create_line(left, bottom, right, bottom, fill=GUI_THEME["border"], width=1)

        for label, color in self.series:
            values = self._data.get(label, [])
            if len(values) < 2:
                continue
            transformed = self._transform_values(values)
            points = []
            x_step = plot_width / max(len(transformed) - 1, 1)
            for idx, value in enumerate(transformed):
                x = left + idx * x_step
                y = top + (y_max - value) / max(y_max - y_min, 1e-12) * plot_height
                points.extend((x, y))
            self.create_line(*points, fill=color, width=2, smooth=True)

        legend_x = right - 8
        for label, color in reversed(self.series):
            latest = self._data.get(label, [])
            caption = f"{label}: {latest[-1]:.3f}" if latest else f"{label}: -"
            self.create_text(legend_x, top + 8, anchor="ne", text=caption, fill=color, font=("Consolas", 8, "bold"))
            legend_x -= 124

        if self._footer:
            self.create_text(left, height - 12, anchor="w", text=self._footer, fill=GUI_THEME["muted"], font=("Segoe UI", 8))


class TimelineChart(tk.Canvas):
    """Canvas-based modulation timeline chart."""

    def __init__(self, master, **kwargs):
        kwargs.setdefault("bg", GUI_THEME["card"])
        kwargs.setdefault("highlightthickness", 0)
        kwargs.setdefault("height", 440)
        super().__init__(master, **kwargs)
        self._schemes = []
        self.bind("<Configure>", lambda _event: self.redraw())

    def set_schemes(self, schemes: list[str]) -> None:
        self._schemes = list(schemes)
        self.redraw()

    def redraw(self) -> None:
        self.delete("all")
        width = max(self.winfo_width(), 360)
        height = max(self.winfo_height(), 240)
        left, top, right, bottom = 72, 28, width - 16, height - 26
        order = list(MODULATION_SCHEMES.keys())
        self.create_rectangle(1, 1, width - 2, height - 2, outline=GUI_THEME["border"], width=1)
        self.create_text(14, 12, anchor="w", text="Modulation Timeline", fill=GUI_THEME["text"], font=("Segoe UI", 10, "bold"))

        row_height = (bottom - top) / max(len(order), 1)
        for index, scheme in enumerate(order):
            y = top + row_height * index + row_height / 2
            self.create_line(left, y, right, y, fill=GUI_THEME["grid"], dash=(2, 3))
            self.create_text(left - 10, y, anchor="e", text=scheme, fill=MODULATION_SCHEMES[scheme]["color"], font=("Consolas", 9, "bold"))

        if not self._schemes:
            self.create_text(width / 2, height / 2, text="Waiting for decisions...", fill=GUI_THEME["muted"], font=("Segoe UI", 9))
            return

        x_step = (right - left) / max(len(self._schemes) - 1, 1)
        previous = None
        for idx, scheme in enumerate(self._schemes):
            y_index = order.index(scheme)
            y = top + row_height * y_index + row_height / 2
            x = left + idx * x_step
            color = MODULATION_SCHEMES[scheme]["color"]
            if previous is not None:
                self.create_line(previous[0], previous[1], x, y, fill=GUI_THEME["border"], width=1)
            self.create_oval(x - 4, y - 4, x + 4, y + 4, fill=color, outline="")
            previous = (x, y)

        self.create_text(right, bottom + 10, anchor="e", text=f"Decisions shown: {len(self._schemes)}", fill=GUI_THEME["muted"], font=("Segoe UI", 8))


class ConstellationChart(tk.Canvas):
    """Canvas-based constellation renderer."""

    def __init__(self, master, **kwargs):
        kwargs.setdefault("bg", GUI_THEME["card"])
        kwargs.setdefault("highlightthickness", 0)
        kwargs.setdefault("height", 480)
        super().__init__(master, **kwargs)
        self._scheme = "BPSK"
        self._snr_db = 0.0
        self.bind("<Configure>", lambda _event: self.redraw())

    def set_scheme(self, scheme: str, snr_db: float) -> None:
        self._scheme = scheme
        self._snr_db = snr_db
        self.redraw()

    def _ideal_points(self) -> np.ndarray:
        scheme = self._scheme
        if scheme == "BPSK":
            ideal = [(-1, 0), (1, 0)]
        elif scheme == "QPSK":
            scale = 1 / np.sqrt(2)
            ideal = [(-scale, -scale), (scale, -scale), (scale, scale), (-scale, scale)]
        elif scheme == "8PSK":
            ideal = [(np.cos(index * np.pi / 4), np.sin(index * np.pi / 4)) for index in range(8)]
        elif scheme == "16QAM":
            levels = [-3, -1, 1, 3]
            ideal = [(x, y) for x in levels for y in levels]
        elif scheme == "64QAM":
            levels = np.arange(-7, 8, 2)
            ideal = [(x, y) for x in levels for y in levels]
        else:
            levels = np.arange(-15, 16, 2)
            ideal = [(x, y) for x in levels for y in levels]

        points = np.asarray(ideal, dtype=np.float32)
        scale = float(np.max(np.abs(points)) or 1.0)
        return points / scale

    def redraw(self) -> None:
        self.delete("all")
        width = max(self.winfo_width(), 360)
        height = max(self.winfo_height(), 260)
        left, top, right, bottom = 38, 34, width - 22, height - 26
        self.create_rectangle(1, 1, width - 2, height - 2, outline=GUI_THEME["border"], width=1)
        self.create_text(
            14,
            12,
            anchor="w",
            text=f"Constellation - {self._scheme} | SNR {self._snr_db:.1f} dB",
            fill=GUI_THEME["text"],
            font=("Segoe UI", 10, "bold"),
        )

        center_x = (left + right) / 2
        center_y = (top + bottom) / 2
        radius = min(right - left, bottom - top) / 2 - 16
        self.create_line(center_x, top, center_x, bottom, fill=GUI_THEME["border"])
        self.create_line(left, center_y, right, center_y, fill=GUI_THEME["border"])

        for step in range(5):
            offset = radius * step / 4
            self.create_rectangle(center_x - offset, center_y - offset, center_x + offset, center_y + offset, outline=GUI_THEME["grid"])

        ideal = self._ideal_points()
        rng = np.random.default_rng(1234)
        noise_std = max(0.02, 10 ** (-self._snr_db / 20.0) * 0.45)
        samples = ideal[rng.integers(0, len(ideal), size=700)] + rng.normal(0.0, noise_std, size=(700, 2))
        color = MODULATION_SCHEMES.get(self._scheme, {}).get("color", GUI_THEME["accent"])

        for point in samples:
            px = center_x + point[0] * radius * 0.88
            py = center_y - point[1] * radius * 0.88
            self.create_oval(px - 1.2, py - 1.2, px + 1.2, py + 1.2, fill=color, outline="")

        for point in ideal:
            px = center_x + point[0] * radius * 0.88
            py = center_y - point[1] * radius * 0.88
            self.create_line(px - 5, py, px + 5, py, fill="white", width=1.5)
            self.create_line(px, py - 5, px, py + 5, fill="white", width=1.5)

        self.create_text(center_x, bottom + 10, text="I/Q plane", fill=GUI_THEME["muted"], font=("Segoe UI", 8))


class DistributionChart(tk.Canvas):
    """Bar chart showing modulation usage distribution."""

    def __init__(self, master, title: str = "Distribution", **kwargs):
        kwargs.setdefault("bg", GUI_THEME["card"])
        kwargs.setdefault("highlightthickness", 0)
        kwargs.setdefault("height", 220)
        super().__init__(master, **kwargs)
        self.title = title
        self._counts = Counter()
        self.bind("<Configure>", lambda _event: self.redraw())

    def set_schemes(self, schemes: list[str]) -> None:
        self._counts = Counter(schemes)
        self.redraw()

    def redraw(self) -> None:
        self.delete("all")
        width = max(self.winfo_width(), 320)
        height = max(self.winfo_height(), 200)
        left, top, right, bottom = 32, 28, width - 18, height - 32
        self.create_rectangle(1, 1, width - 2, height - 2, outline=GUI_THEME["border"], width=1)
        self.create_text(14, 12, anchor="w", text=self.title, fill=GUI_THEME["text"], font=("Segoe UI", 9, "bold"))

        labels = list(MODULATION_SCHEMES.keys())
        values = [self._counts.get(label, 0) for label in labels]
        max_value = max(values) if any(values) else 1
        bar_width = (right - left) / max(len(labels), 1)

        for index, label in enumerate(labels):
            x0 = left + index * bar_width + 6
            x1 = left + (index + 1) * bar_width - 6
            bar_height = 0 if max_value == 0 else (values[index] / max_value) * (bottom - top)
            y0 = bottom - bar_height
            color = MODULATION_SCHEMES[label]["color"]
            self.create_rectangle(x0, y0, x1, bottom, fill=color, outline="")
            self.create_text((x0 + x1) / 2, bottom + 12, text=label, fill=GUI_THEME["muted"], font=("Consolas", 7))
            self.create_text((x0 + x1) / 2, y0 - 8, text=str(values[index]), fill=color, font=("Consolas", 8, "bold"))
