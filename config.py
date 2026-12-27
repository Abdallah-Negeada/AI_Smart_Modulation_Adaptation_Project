"""
Project-wide configuration constants.
"""

from __future__ import annotations

from pathlib import Path

PROJECT_NAME = "AI Smart Modulation Adaptation System"
WINDOW_TITLE = "AI Smart Modulation Adaptation System | 5G/6G Wireless Intelligence"

# ---------------------------------------------------------------------------
# Modulation Schemes
# ---------------------------------------------------------------------------
MODULATION_SCHEMES = {
    "BPSK": {"bits_per_symbol": 1, "min_snr": 0, "color": "#00D4FF"},
    "QPSK": {"bits_per_symbol": 2, "min_snr": 6, "color": "#00FF88"},
    "8PSK": {"bits_per_symbol": 3, "min_snr": 10, "color": "#FFD700"},
    "16QAM": {"bits_per_symbol": 4, "min_snr": 14, "color": "#FF8C00"},
    "64QAM": {"bits_per_symbol": 6, "min_snr": 20, "color": "#FF4500"},
    "256QAM": {"bits_per_symbol": 8, "min_snr": 28, "color": "#FF1493"},
}

# ---------------------------------------------------------------------------
# Channel Parameters
# ---------------------------------------------------------------------------
CHANNEL_BANDWIDTH_HZ = 20e6
SYMBOL_RATE = 15e3
NOISE_FIGURE_DB = 7.0
THERMAL_NOISE_DBM = -174.0
REFERENCE_DISTANCE_M = 1.0

# ---------------------------------------------------------------------------
# AI / ML Parameters
# ---------------------------------------------------------------------------
RL_LEARNING_RATE = 0.08
RL_DISCOUNT_FACTOR = 0.95
RL_EPSILON_START = 1.0
RL_EPSILON_END = 0.05
RL_EPSILON_DECAY = 0.995
REPLAY_BUFFER_SIZE = 10_000
BATCH_SIZE = 64
NN_HIDDEN_LAYERS = [96, 48, 24]
NN_EPOCHS = 34
NN_BATCH_SIZE = 128
NN_LEARNING_RATE = 0.006
NN_REGULARIZATION = 1e-4

# ---------------------------------------------------------------------------
# Real-time Loop
# ---------------------------------------------------------------------------
UPDATE_INTERVAL_MS = 350
SIMULATION_STEP_MS = 100
HISTORY_LENGTH = 200

# ---------------------------------------------------------------------------
# BER Thresholds
# ---------------------------------------------------------------------------
BER_EXCELLENT = 1e-5
BER_GOOD = 1e-4
BER_ACCEPTABLE = 1e-3
BER_POOR = 1e-2

# ---------------------------------------------------------------------------
# Fading Models
# ---------------------------------------------------------------------------
FADING_MODELS = ["AWGN", "Rayleigh", "Rician", "Nakagami"]
DEFAULT_FADING = "Rayleigh"

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models" / "saved"
DATA_DIR = BASE_DIR / "data"
LOGS_DIR = DATA_DIR / "logs"
EXPORTS_DIR = BASE_DIR / "exports"


def ensure_runtime_dirs() -> None:
    """Create runtime directories used by the application."""
    for directory in (MODELS_DIR, DATA_DIR, LOGS_DIR, EXPORTS_DIR):
        directory.mkdir(parents=True, exist_ok=True)


ensure_runtime_dirs()

# ---------------------------------------------------------------------------
# GUI Theme
# ---------------------------------------------------------------------------
BG_DARK = "#0A0E1A"
BG_CARD = "#111827"
BG_PANEL = "#141E30"
BG_HEADER = "#0D1525"
ACCENT_BLUE = "#00D4FF"
ACCENT_GREEN = "#00FF88"
ACCENT_ORANGE = "#FF8C00"
ACCENT_RED = "#FF5C5C"
ACCENT_PURPLE = "#A855F7"
TEXT_PRIMARY = "#FFFFFF"
TEXT_SECONDARY = "#8B9BB4"
BORDER_COLOR = "#1E3A5F"
GRID_COLOR = "#1A2640"

GUI_THEME = {
    "bg": BG_DARK,
    "card": BG_CARD,
    "panel": BG_PANEL,
    "header": BG_HEADER,
    "accent": ACCENT_BLUE,
    "green": ACCENT_GREEN,
    "orange": ACCENT_ORANGE,
    "red": ACCENT_RED,
    "purple": ACCENT_PURPLE,
    "text": TEXT_PRIMARY,
    "muted": TEXT_SECONDARY,
    "border": BORDER_COLOR,
    "grid": GRID_COLOR,
}

