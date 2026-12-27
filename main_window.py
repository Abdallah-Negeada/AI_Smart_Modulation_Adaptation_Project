"""
Professional GUI for the AI Smart Modulation Adaptation System.
"""

from __future__ import annotations

import shutil
import threading
import time
import tkinter as tk
from collections import Counter
from tkinter import filedialog, messagebox, ttk

import numpy as np

from ai.decision_engine import DecisionEngine
from config import (
    BATCH_SIZE,
    DEFAULT_FADING,
    EXPORTS_DIR,
    FADING_MODELS,
    GUI_THEME,
    HISTORY_LENGTH,
    MODULATION_SCHEMES,
    UPDATE_INTERVAL_MS,
    WINDOW_TITLE,
)
from core.ber_calculator import BERCalculator
from core.channel_simulator import ChannelSimulator
from gui.widgets import ConstellationChart, DistributionChart, LineChart, TimelineChart
from utils.data_logger import DataLogger


class ModulationApp:
    """Main application window."""

    def __init__(self, root: tk.Tk, auto_train: bool = True) -> None:
        self.root = root
        self.auto_train = auto_train
        self.theme = GUI_THEME
        self._running = False
        self._step = 0
        self._lock = threading.Lock()
        self._max_points = HISTORY_LENGTH
        self._latest = None
        self._sim_thread = None

        self.history = {
            key: []
            for key in (
                "snr",
                "ber",
                "throughput",
                "scheme",
                "reward",
                "time",
                "trad_ber",
                "trad_throughput",
            )
        }

        self._configure_root()
        self._init_components()
        self._build_styles()
        self._build_header()
        self._build_body()
        self._build_status_bar()

        if self.auto_train:
            self._set_status("Initializing AI models...", self.theme["orange"])
            self.root.after(250, self._background_train)
        else:
            self._set_status("System ready. Press START to begin simulation.", self.theme["green"])

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def _configure_root(self) -> None:
        self.root.title(WINDOW_TITLE)
        self.root.geometry("1580x940")
        self.root.minsize(1260, 780)
        self.root.configure(bg=self.theme["bg"])
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _init_components(self) -> None:
        self.simulator = ChannelSimulator(fading_model=DEFAULT_FADING)
        self.calc = BERCalculator()
        self.engine = DecisionEngine()
        self.logger = DataLogger()
        self._traditional_selector = __import__("core.modulation_selector", fromlist=["TraditionalSelector"]).TraditionalSelector()

    def _build_styles(self) -> None:
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("Dark.TNotebook", background=self.theme["bg"], borderwidth=0)
        style.configure(
            "Dark.TNotebook.Tab",
            background=self.theme["card"],
            foreground=self.theme["muted"],
            padding=(12, 6),
            borderwidth=0,
            font=("Segoe UI", 9),
        )
        style.map(
            "Dark.TNotebook.Tab",
            background=[("selected", self.theme["panel"])],
            foreground=[("selected", self.theme["accent"])],
        )
        style.configure("Dark.Horizontal.TProgressbar", troughcolor=self.theme["card"], background=self.theme["accent"], bordercolor=self.theme["border"], lightcolor=self.theme["accent"], darkcolor=self.theme["accent"])

    # ------------------------------------------------------------------
    # Header / layout
    # ------------------------------------------------------------------

    def _build_header(self) -> None:
        header = tk.Frame(self.root, bg=self.theme["header"], height=68)
        header.pack(fill="x", side="top")
        header.pack_propagate(False)

        title_block = tk.Frame(header, bg=self.theme["header"])
        title_block.pack(side="left", padx=18, pady=10)
        tk.Label(
            title_block,
            text="AI Smart Modulation Adaptation System",
            bg=self.theme["header"],
            fg=self.theme["text"],
            font=("Segoe UI", 17, "bold"),
        ).pack(anchor="w")
        tk.Label(
            title_block,
            text="5G/6G wireless intelligence platform for adaptive modulation",
            bg=self.theme["header"],
            fg=self.theme["muted"],
            font=("Segoe UI", 9),
        ).pack(anchor="w")

        button_cfg = {
            "bg": self.theme["panel"],
            "fg": self.theme["text"],
            "relief": "flat",
            "activebackground": self.theme["border"],
            "activeforeground": self.theme["accent"],
            "padx": 12,
            "pady": 7,
            "font": ("Segoe UI", 9),
            "cursor": "hand2",
        }

        tk.Button(header, text="Settings", command=self._show_settings, **button_cfg).pack(side="right", padx=(6, 18), pady=14)
        tk.Button(header, text="Export CSV", command=self._export_csv, **button_cfg).pack(side="right", padx=6, pady=14)
        tk.Button(header, text="Retrain AI", command=self._retrain_ai, **button_cfg).pack(side="right", padx=6, pady=14)

        self._clock_var = tk.StringVar(value="00:00:00")
        tk.Label(
            header,
            textvariable=self._clock_var,
            bg=self.theme["header"],
            fg=self.theme["accent"],
            font=("Consolas", 11, "bold"),
        ).pack(side="right", padx=12)
        self._update_clock()

    def _build_body(self) -> None:
        body = tk.Frame(self.root, bg=self.theme["bg"])
        body.pack(fill="both", expand=True, padx=6, pady=6)

        left = tk.Frame(body, bg=self.theme["panel"], width=280)
        left.pack(side="left", fill="y", padx=(0, 4))
        left.pack_propagate(False)
        self._build_left_panel(left)

        center = tk.Frame(body, bg=self.theme["bg"])
        center.pack(side="left", fill="both", expand=True, padx=4)
        self._build_center_panel(center)

        right = tk.Frame(body, bg=self.theme["panel"], width=300)
        right.pack(side="right", fill="y", padx=(4, 0))
        right.pack_propagate(False)
        self._build_right_panel(right)

    def _build_left_panel(self, parent: tk.Frame) -> None:
        self._section(parent, "Simulation Control")

        buttons = tk.Frame(parent, bg=self.theme["panel"])
        buttons.pack(fill="x", padx=10, pady=6)
        self._start_btn = tk.Button(
            buttons,
            text="START",
            command=self._toggle_simulation,
            bg=self.theme["green"],
            fg="#04140B",
            relief="flat",
            font=("Segoe UI", 10, "bold"),
            cursor="hand2",
            padx=10,
            pady=7,
        )
        self._start_btn.pack(side="left", fill="x", expand=True, padx=(0, 4))
        tk.Button(
            buttons,
            text="RESET",
            command=self._reset,
            bg=self.theme["border"],
            fg=self.theme["text"],
            relief="flat",
            font=("Segoe UI", 10),
            cursor="hand2",
            padx=10,
            pady=7,
        ).pack(side="left", fill="x", expand=True, padx=(4, 0))

        self._section(parent, "Simulation Speed")
        self._speed_var = tk.IntVar(value=500)
        speed_row = tk.Frame(parent, bg=self.theme["panel"])
        speed_row.pack(fill="x", padx=10, pady=4)
        for label, value in (("Slow", 1000), ("Normal", 500), ("Fast", 150)):
            tk.Radiobutton(
                speed_row,
                text=label,
                value=value,
                variable=self._speed_var,
                bg=self.theme["panel"],
                fg=self.theme["text"],
                selectcolor=self.theme["card"],
                activebackground=self.theme["panel"],
                font=("Segoe UI", 9),
            ).pack(side="left", padx=6)

        self._section(parent, "Channel Parameters")
        self._snr_var = tk.DoubleVar(value=20.0)
        self._distance_var = tk.DoubleVar(value=200.0)
        self._mobility_var = tk.DoubleVar(value=30.0)
        self._tx_power_var = tk.DoubleVar(value=23.0)
        self._manual_snr = tk.BooleanVar(value=False)

        tk.Checkbutton(
            parent,
            text="Manual SNR override",
            variable=self._manual_snr,
            command=self._toggle_manual_snr,
            bg=self.theme["panel"],
            fg=self.theme["accent"],
            selectcolor=self.theme["card"],
            activebackground=self.theme["panel"],
            font=("Segoe UI", 9),
        ).pack(anchor="w", padx=10, pady=(0, 4))

        self._snr_scale = self._slider(parent, "SNR (dB)", self._snr_var, -5, 40, self._on_snr_change)
        self._slider(parent, "Distance (m)", self._distance_var, 50, 2000, self._on_distance_change)
        self._slider(parent, "Mobility (km/h)", self._mobility_var, 0, 250, self._on_mobility_change)
        self._slider(parent, "TX Power (dBm)", self._tx_power_var, 0, 46, self._on_tx_power_change)

        self._section(parent, "Fading Model")
        self._fading_var = tk.StringVar(value=DEFAULT_FADING)
        fade_frame = tk.Frame(parent, bg=self.theme["panel"])
        fade_frame.pack(fill="x", padx=10, pady=4)
        for index, model in enumerate(FADING_MODELS):
            tk.Radiobutton(
                fade_frame,
                text=model,
                value=model,
                variable=self._fading_var,
                command=self._on_fading_change,
                bg=self.theme["panel"],
                fg=self.theme["text"],
                selectcolor=self.theme["card"],
                activebackground=self.theme["panel"],
                font=("Segoe UI", 9),
            ).grid(row=index // 2, column=index % 2, sticky="w", padx=6, pady=2)

        self._section(parent, "Interference Burst")
        burst_row = tk.Frame(parent, bg=self.theme["panel"])
        burst_row.pack(fill="x", padx=10, pady=4)
        self._burst_var = tk.DoubleVar(value=-70.0)
        tk.Scale(
            burst_row,
            from_=-120,
            to=-40,
            variable=self._burst_var,
            orient="horizontal",
            bg=self.theme["panel"],
            fg=self.theme["text"],
            highlightbackground=self.theme["panel"],
            troughcolor=self.theme["border"],
            showvalue=False,
            sliderlength=14,
            length=150,
        ).pack(side="left")
        tk.Button(
            burst_row,
            text="Inject",
            command=self._inject_burst,
            bg=self.theme["red"],
            fg=self.theme["text"],
            relief="flat",
            cursor="hand2",
            padx=10,
            pady=5,
            font=("Segoe UI", 9, "bold"),
        ).pack(side="left", padx=6)

        self._section(parent, "AI Engine Mode")
        self._mode_var = tk.StringVar(value="AI")
        for mode, description in (
            ("AI", "Hybrid fusion"),
            ("NN-Only", "Neural network"),
            ("RL-Only", "Reinforcement learning"),
            ("Traditional", "Threshold baseline"),
        ):
            row = tk.Frame(parent, bg=self.theme["panel"])
            row.pack(fill="x", padx=10, pady=2)
            tk.Radiobutton(
                row,
                text=mode,
                value=mode,
                variable=self._mode_var,
                command=self._on_mode_change,
                bg=self.theme["panel"],
                fg=self.theme["accent"],
                selectcolor=self.theme["card"],
                activebackground=self.theme["panel"],
                font=("Segoe UI", 9, "bold"),
            ).pack(side="left")
            tk.Label(row, text=description, bg=self.theme["panel"], fg=self.theme["muted"], font=("Segoe UI", 8)).pack(side="left", padx=6)

    def _build_center_panel(self, parent: tk.Frame) -> None:
        notebook = ttk.Notebook(parent, style="Dark.TNotebook")
        notebook.pack(fill="both", expand=True)

        metrics_tab = tk.Frame(notebook, bg=self.theme["bg"])
        timeline_tab = tk.Frame(notebook, bg=self.theme["bg"])
        constellation_tab = tk.Frame(notebook, bg=self.theme["bg"])
        comparison_tab = tk.Frame(notebook, bg=self.theme["bg"])

        notebook.add(metrics_tab, text=" Live Metrics ")
        notebook.add(timeline_tab, text=" Modulation Timeline ")
        notebook.add(constellation_tab, text=" Constellation ")
        notebook.add(comparison_tab, text=" AI vs Traditional ")

        self._build_metrics_tab(metrics_tab)
        self._build_timeline_tab(timeline_tab)
        self._build_constellation_tab(constellation_tab)
        self._build_comparison_tab(comparison_tab)

    def _build_metrics_tab(self, parent: tk.Frame) -> None:
        self._snr_chart = LineChart(parent, "Signal-to-Noise Ratio (SNR)", [("SNR", self.theme["accent"])])
        self._snr_chart.pack(fill="both", expand=True, pady=(0, 6))
        self._ber_chart = LineChart(parent, "Bit Error Rate (BER)", [("BER", self.theme["red"])], log_scale=True)
        self._ber_chart.pack(fill="both", expand=True, pady=6)
        self._throughput_chart = LineChart(parent, "Throughput (Mbps)", [("Throughput", self.theme["green"])])
        self._throughput_chart.pack(fill="both", expand=True, pady=(6, 0))

    def _build_timeline_tab(self, parent: tk.Frame) -> None:
        self._timeline_chart = TimelineChart(parent)
        self._timeline_chart.pack(fill="both", expand=True)

    def _build_constellation_tab(self, parent: tk.Frame) -> None:
        self._constellation_chart = ConstellationChart(parent)
        self._constellation_chart.pack(fill="both", expand=True)

    def _build_comparison_tab(self, parent: tk.Frame) -> None:
        grid = tk.Frame(parent, bg=self.theme["bg"])
        grid.pack(fill="both", expand=True)
        grid.grid_columnconfigure(0, weight=1)
        grid.grid_columnconfigure(1, weight=1)
        grid.grid_rowconfigure(0, weight=1)
        grid.grid_rowconfigure(1, weight=1)

        self._compare_ber_chart = LineChart(
            grid,
            "BER: AI vs Traditional",
            [("AI", self.theme["accent"]), ("Traditional", self.theme["orange"])],
            log_scale=True,
        )
        self._compare_ber_chart.grid(row=0, column=0, sticky="nsew", padx=4, pady=4)

        self._compare_tp_chart = LineChart(
            grid,
            "Throughput: AI vs Traditional",
            [("AI", self.theme["green"]), ("Traditional", self.theme["orange"])],
        )
        self._compare_tp_chart.grid(row=0, column=1, sticky="nsew", padx=4, pady=4)

        self._distribution_chart = DistributionChart(grid, title="Modulation Distribution")
        self._distribution_chart.grid(row=1, column=0, sticky="nsew", padx=4, pady=4)

        self._theory_chart = LineChart(
            grid,
            "Theoretical BER vs SNR",
            [(scheme, info["color"]) for scheme, info in MODULATION_SCHEMES.items()],
            log_scale=True,
        )
        self._theory_chart.grid(row=1, column=1, sticky="nsew", padx=4, pady=4)

    def _build_right_panel(self, parent: tk.Frame) -> None:
        self._section(parent, "Current Decision")

        badge = tk.Frame(parent, bg=self.theme["card"])
        badge.pack(fill="x", padx=10, pady=6)
        self._scheme_var = tk.StringVar(value="--")
        self._scheme_label = tk.Label(
            badge,
            textvariable=self._scheme_var,
            bg=self.theme["card"],
            fg=self.theme["accent"],
            font=("Segoe UI", 30, "bold"),
            pady=10,
        )
        self._scheme_label.pack(fill="x")

        tk.Label(parent, text="AI confidence", bg=self.theme["panel"], fg=self.theme["muted"], font=("Segoe UI", 8)).pack(anchor="w", padx=12)
        self._confidence_bar = ttk.Progressbar(parent, style="Dark.Horizontal.TProgressbar", maximum=100)
        self._confidence_bar.pack(fill="x", padx=12, pady=(0, 6))

        self._section(parent, "Live Metrics")
        self._metric_vars = {}
        for key, unit, color in (
            ("SNR", "dB", self.theme["accent"]),
            ("BER", "", self.theme["red"]),
            ("Throughput", "Mbps", self.theme["green"]),
            ("Reward", "", self.theme["purple"]),
            ("Latency", "ms", self.theme["muted"]),
            ("Epsilon", "", self.theme["orange"]),
        ):
            self._metric_card(parent, key, unit, color)

        self._section(parent, "Scheme Probabilities")
        self._probability_rows = {}
        for scheme, info in MODULATION_SCHEMES.items():
            row = tk.Frame(parent, bg=self.theme["panel"])
            row.pack(fill="x", padx=10, pady=2)
            tk.Label(row, text=scheme, width=8, anchor="w", bg=self.theme["panel"], fg=info["color"], font=("Consolas", 8, "bold")).pack(side="left")
            canvas = tk.Canvas(row, width=132, height=12, bg=self.theme["card"], highlightthickness=0)
            canvas.pack(side="left", padx=4)
            label = tk.Label(row, text="0%", width=6, anchor="e", bg=self.theme["panel"], fg=self.theme["muted"], font=("Consolas", 8))
            label.pack(side="left")
            self._probability_rows[scheme] = (canvas, label, info["color"])

        self._section(parent, "RL Agent Stats")
        self._rl_vars = {}
        for field in ("Steps", "Buffer", "Epsilon", "Reward"):
            row = tk.Frame(parent, bg=self.theme["panel"])
            row.pack(fill="x", padx=10, pady=2)
            tk.Label(row, text=f"{field}:", width=10, anchor="w", bg=self.theme["panel"], fg=self.theme["muted"], font=("Consolas", 8)).pack(side="left")
            variable = tk.StringVar(value="-")
            tk.Label(row, textvariable=variable, bg=self.theme["panel"], fg=self.theme["accent"], font=("Consolas", 8, "bold")).pack(side="right", padx=4)
            self._rl_vars[field] = variable

    def _build_status_bar(self) -> None:
        bar = tk.Frame(self.root, bg=self.theme["header"], height=28)
        bar.pack(fill="x", side="bottom")
        bar.pack_propagate(False)

        self._status_dot = tk.Label(bar, text="●", bg=self.theme["header"], fg=self.theme["red"], font=("Segoe UI", 9))
        self._status_dot.pack(side="left", padx=(10, 4))

        self._status_var = tk.StringVar(value="System ready.")
        tk.Label(bar, textvariable=self._status_var, bg=self.theme["header"], fg=self.theme["muted"], font=("Segoe UI", 9)).pack(side="left")

        self._mode_label_var = tk.StringVar(value="Mode: AI")
        tk.Label(bar, textvariable=self._mode_label_var, bg=self.theme["header"], fg=self.theme["green"], font=("Consolas", 9, "bold")).pack(side="right", padx=18)

        self._step_var = tk.StringVar(value="Step: 0")
        tk.Label(bar, textvariable=self._step_var, bg=self.theme["header"], fg=self.theme["accent"], font=("Consolas", 9, "bold")).pack(side="right")

    # ------------------------------------------------------------------
    # Simulation loop
    # ------------------------------------------------------------------

    def _toggle_simulation(self) -> None:
        if self._running:
            self._running = False
            self._start_btn.config(text="START", bg=self.theme["green"])
            self._set_status("Simulation paused.", self.theme["orange"])
            return

        self._running = True
        self._start_btn.config(text="PAUSE", bg=self.theme["orange"])
        self._set_status("Simulation running...", self.theme["green"])
        self._sim_thread = threading.Thread(target=self._simulation_loop, daemon=True)
        self._sim_thread.start()
        self._schedule_gui_update()

    def _simulation_loop(self) -> None:
        while self._running:
            state = self.simulator.step()
            result = self.engine.decide(state, self._fading_var.get())

            traditional_scheme = self._traditional_selector.select(state)
            traditional_ber = self.calc.compute_ber(traditional_scheme, state.snr_db, self._fading_var.get())
            traditional_tp = self.calc.compute_throughput(traditional_scheme, state.snr_db, traditional_ber)

            with self._lock:
                self._append_history("snr", result["snr_db"])
                self._append_history("ber", max(result["ber"], 1e-12))
                self._append_history("throughput", result["throughput"])
                self._append_history("scheme", result["scheme"])
                self._append_history("reward", result["reward"])
                self._append_history("time", state.timestamp)
                self._append_history("trad_ber", max(traditional_ber, 1e-12))
                self._append_history("trad_throughput", traditional_tp)
                self._latest = result

            self.logger.log(result, self._fading_var.get())
            self._step += 1
            time.sleep(self._speed_var.get() / 1000.0)

    def _append_history(self, key: str, value) -> None:
        series = self.history[key]
        series.append(value)
        if len(series) > self._max_points:
            series.pop(0)

    def _schedule_gui_update(self) -> None:
        if self._running:
            self._update_gui()
            self.root.after(UPDATE_INTERVAL_MS, self._schedule_gui_update)

    def _update_gui(self) -> None:
        with self._lock:
            if not self.history["snr"]:
                return
            snapshot = {key: list(values) for key, values in self.history.items()}
            result = self._latest

        if result is None:
            return

        self._snr_chart.set_series({"SNR": snapshot["snr"]}, footer=f"Current fading: {self._fading_var.get()}")
        self._ber_chart.set_series({"BER": snapshot["ber"]}, y_range=(1e-10, 1.0), footer="Target BER threshold: 1e-3")
        self._throughput_chart.set_series({"Throughput": snapshot["throughput"]}, footer=f"Current mode: {result['mode']}")
        self._timeline_chart.set_schemes(snapshot["scheme"])
        self._constellation_chart.set_scheme(result["scheme"], result["snr_db"])
        self._compare_ber_chart.set_series({"AI": snapshot["ber"], "Traditional": snapshot["trad_ber"]}, y_range=(1e-10, 1.0))
        self._compare_tp_chart.set_series({"AI": snapshot["throughput"], "Traditional": snapshot["trad_throughput"]})
        self._distribution_chart.set_schemes(snapshot["scheme"])

        snr_range = np.linspace(-5, 40, 50)
        theory_series = {}
        for scheme in MODULATION_SCHEMES:
            theory_series[scheme] = [max(self.calc.compute_ber(scheme, value, self._fading_var.get()), 1e-12) for value in snr_range]
        self._theory_chart.set_series(theory_series, y_range=(1e-10, 1.0), footer="Curves update with the selected fading model")

        self._scheme_var.set(result["scheme"])
        self._scheme_label.config(fg=MODULATION_SCHEMES[result["scheme"]]["color"])
        self._confidence_bar["value"] = result.get("confidence", 0.5) * 100

        self._update_metric("SNR", f"{result['snr_db']:.1f}")
        self._update_metric("BER", f"{result['ber']:.2e}")
        self._update_metric("Throughput", f"{result['throughput']:.2f}")
        self._update_metric("Reward", f"{result['reward']:.2f}")
        self._update_metric("Latency", f"{result['latency_ms']:.2f}")
        self._update_metric("Epsilon", f"{result['epsilon']:.4f}")

        probabilities = result.get("nn_proba", {})
        for scheme, (canvas, label, color) in self._probability_rows.items():
            canvas.delete("all")
            probability = probabilities.get(scheme, 0.0)
            width = int(132 * probability)
            if width > 0:
                canvas.create_rectangle(0, 0, width, 12, fill=color, outline="")
            label.config(text=f"{probability * 100:.0f}%")

        rewards = snapshot["reward"][-50:]
        reward_avg = float(np.mean(rewards)) if rewards else 0.0
        rl_stats = self.engine.get_rl_stats()
        self._rl_vars["Steps"].set(str(rl_stats.get("steps", 0)))
        self._rl_vars["Buffer"].set(str(rl_stats.get("buffer_size", 0)))
        self._rl_vars["Epsilon"].set(f"{rl_stats.get('epsilon', 0.0):.4f}")
        self._rl_vars["Reward"].set(f"{reward_avg:.2f}")

        self._step_var.set(f"Step: {self._step}")
        self._mode_label_var.set(f"Mode: {result['mode']}")

    # ------------------------------------------------------------------
    # Widgets / helpers
    # ------------------------------------------------------------------

    def _section(self, parent: tk.Widget, title: str) -> None:
        tk.Label(
            parent,
            text=f"  {title}",
            bg=self.theme["border"],
            fg=self.theme["accent"],
            font=("Segoe UI", 8, "bold"),
            anchor="w",
        ).pack(fill="x", pady=(8, 2))

    def _slider(self, parent, label, variable, from_, to, command):
        frame = tk.Frame(parent, bg=self.theme["panel"])
        frame.pack(fill="x", padx=10, pady=2)
        row = tk.Frame(frame, bg=self.theme["panel"])
        row.pack(fill="x")
        tk.Label(row, text=label, bg=self.theme["panel"], fg=self.theme["muted"], font=("Segoe UI", 8)).pack(side="left")
        tk.Label(row, textvariable=variable, bg=self.theme["panel"], fg=self.theme["accent"], font=("Consolas", 8), width=7, anchor="e").pack(side="right")
        scale = tk.Scale(
            frame,
            from_=from_,
            to=to,
            orient="horizontal",
            variable=variable,
            command=command,
            showvalue=False,
            bg=self.theme["panel"],
            fg=self.theme["text"],
            highlightbackground=self.theme["panel"],
            troughcolor=self.theme["border"],
            activebackground=self.theme["accent"],
            sliderlength=14,
            length=235,
        )
        scale.pack(fill="x")
        return scale

    def _metric_card(self, parent: tk.Frame, key: str, unit: str, color: str) -> None:
        card = tk.Frame(parent, bg=self.theme["card"])
        card.pack(fill="x", padx=10, pady=2)
        tk.Label(card, text=f"{key}:", bg=self.theme["card"], fg=self.theme["muted"], font=("Segoe UI", 8), width=11, anchor="w").pack(side="left", padx=4, pady=6)
        variable = tk.StringVar(value="-")
        if unit:
            tk.Label(card, text=unit, bg=self.theme["card"], fg=self.theme["muted"], font=("Segoe UI", 8)).pack(side="right", padx=(0, 6))
        tk.Label(card, textvariable=variable, bg=self.theme["card"], fg=color, font=("Consolas", 10, "bold")).pack(side="right", padx=4)
        self._metric_vars[key] = variable

    def _update_metric(self, key: str, value: str) -> None:
        if key in self._metric_vars:
            self._metric_vars[key].set(value)

    def _set_status(self, message: str, color: str | None = None) -> None:
        self._status_var.set(message)
        if color:
            self._status_dot.config(fg=color)

    def _update_clock(self) -> None:
        self._clock_var.set(time.strftime("%H:%M:%S"))
        self.root.after(1000, self._update_clock)

    # ------------------------------------------------------------------
    # Control callbacks
    # ------------------------------------------------------------------

    def _toggle_manual_snr(self) -> None:
        if self._manual_snr.get():
            self.simulator.set_snr_manual(self._snr_var.get())
            self._set_status("Manual SNR override enabled.", self.theme["orange"])
        else:
            self.simulator.clear_snr_manual()
            self._set_status("Manual SNR override disabled.", self.theme["green"])

    def _on_snr_change(self, _event=None) -> None:
        if self._manual_snr.get():
            self.simulator.set_snr_manual(self._snr_var.get())

    def _on_distance_change(self, _event=None) -> None:
        self.simulator.set_distance(self._distance_var.get())

    def _on_mobility_change(self, _event=None) -> None:
        self.simulator.set_mobility(self._mobility_var.get())

    def _on_tx_power_change(self, _event=None) -> None:
        self.simulator.set_tx_power(self._tx_power_var.get())

    def _on_fading_change(self) -> None:
        self.simulator.set_fading_model(self._fading_var.get())
        self._set_status(f"Fading model changed to {self._fading_var.get()}.", self.theme["accent"])

    def _on_mode_change(self) -> None:
        self.engine.set_mode(self._mode_var.get())
        self._mode_label_var.set(f"Mode: {self._mode_var.get()}")

    def _inject_burst(self) -> None:
        self.simulator.inject_interference(self._burst_var.get())
        self._set_status(f"Interference burst injected at {self._burst_var.get():.0f} dBm.", self.theme["red"])

    def _reset(self) -> None:
        was_running = self._running
        self._running = False
        time.sleep(0.12)
        self.history = {key: [] for key in self.history}
        self._latest = None
        self._step = 0
        self.simulator = ChannelSimulator(fading_model=self._fading_var.get())
        if self._manual_snr.get():
            self.simulator.set_snr_manual(self._snr_var.get())
        self.engine._prev_state = None
        self.engine._prev_scheme = "BPSK"
        self._traditional_selector.reset()
        self._scheme_var.set("--")
        self._confidence_bar["value"] = 0
        for variable in self._metric_vars.values():
            variable.set("-")
        self._timeline_chart.set_schemes([])
        self._distribution_chart.set_schemes([])
        self._set_status("System reset.", self.theme["orange"])
        if was_running:
            self._toggle_simulation()

    # ------------------------------------------------------------------
    # Background training
    # ------------------------------------------------------------------

    def _background_train(self) -> None:
        def train() -> None:
            try:
                self.engine.train_nn(n_samples=4_000, callback=lambda message: self._set_status(message, self.theme["orange"]))
                self._set_status("AI models ready. Press START to begin.", self.theme["green"])
            except Exception as exc:
                self._set_status(f"Training warning: {exc}", self.theme["orange"])

        threading.Thread(target=train, daemon=True).start()

    def _retrain_ai(self) -> None:
        was_running = self._running
        if was_running:
            self._toggle_simulation()
        self._set_status("Retraining AI neural network...", self.theme["orange"])

        def retrain() -> None:
            self.engine.train_nn(n_samples=5_000, callback=lambda message: self._set_status(message, self.theme["orange"]))
            accuracy = self.engine.nn.get_accuracy()
            self._set_status(f"Retraining complete. Accuracy: {accuracy:.1%}", self.theme["green"])
            if was_running:
                self.root.after(250, self._toggle_simulation)

        threading.Thread(target=retrain, daemon=True).start()

    # ------------------------------------------------------------------
    # Dialogs / export
    # ------------------------------------------------------------------

    def _show_settings(self) -> None:
        window = tk.Toplevel(self.root)
        window.title("Settings")
        window.geometry("420x280")
        window.configure(bg=self.theme["bg"])
        window.resizable(False, False)

        tk.Label(window, text="System Settings", bg=self.theme["bg"], fg=self.theme["accent"], font=("Segoe UI", 13, "bold")).pack(pady=12)

        entries = {}
        for label, value in (
            ("History Length", str(self._max_points)),
            ("NN Training Samples", "5000"),
            ("RL Batch Size", str(BATCH_SIZE)),
        ):
            row = tk.Frame(window, bg=self.theme["bg"])
            row.pack(fill="x", padx=20, pady=6)
            tk.Label(row, text=label, bg=self.theme["bg"], fg=self.theme["muted"], width=18, anchor="w", font=("Segoe UI", 9)).pack(side="left")
            entry = tk.Entry(row, bg=self.theme["card"], fg=self.theme["text"], insertbackground=self.theme["text"], relief="flat", font=("Consolas", 9))
            entry.insert(0, value)
            entry.pack(side="right", fill="x", expand=True)
            entries[label] = entry

        def apply_settings() -> None:
            try:
                self._max_points = max(40, int(entries["History Length"].get()))
            except ValueError:
                pass
            self._set_status("Settings applied.", self.theme["green"])
            window.destroy()

        tk.Button(
            window,
            text="Apply",
            command=apply_settings,
            bg=self.theme["accent"],
            fg="#00131A",
            relief="flat",
            cursor="hand2",
            font=("Segoe UI", 10, "bold"),
            padx=20,
            pady=7,
        ).pack(pady=16)

    def _export_csv(self) -> None:
        default_path = EXPORTS_DIR / f"modulation_session_{time.strftime('%Y%m%d_%H%M%S')}.csv"
        destination = filedialog.asksaveasfilename(
            title="Export session CSV",
            defaultextension=".csv",
            initialfile=default_path.name,
            filetypes=[("CSV files", "*.csv")],
        )
        if not destination:
            return
        try:
            shutil.copy2(self.logger.path, destination)
            self._set_status(f"CSV exported to {destination}.", self.theme["green"])
        except Exception as exc:
            messagebox.showerror("Export Error", str(exc))

    # ------------------------------------------------------------------
    # Shutdown
    # ------------------------------------------------------------------

    def _on_close(self) -> None:
        self._running = False
        time.sleep(0.15)
        try:
            self.engine.rl.save()
        except Exception:
            pass
        try:
            self.logger.close()
        except Exception:
            pass
        self.root.destroy()
