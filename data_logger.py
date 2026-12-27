"""
CSV session logger for simulation results.
"""

from __future__ import annotations

import csv
import time
from pathlib import Path

from config import LOGS_DIR, ensure_runtime_dirs


class DataLogger:
    """Write session data to a timestamped CSV file."""

    FIELDS = [
        "timestamp",
        "step",
        "mode",
        "scheme",
        "snr_db",
        "ber",
        "throughput_mbps",
        "reward",
        "loss",
        "latency_ms",
        "epsilon",
        "fading_model",
        "confidence",
    ]

    def __init__(self) -> None:
        ensure_runtime_dirs()
        filename = f"session_{time.strftime('%Y%m%d_%H%M%S')}.csv"
        self.path = Path(LOGS_DIR) / filename
        self._file = self.path.open("w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._file, fieldnames=self.FIELDS)
        self._writer.writeheader()
        self._counter = 0

    def log(self, result: dict, fading_model: str) -> None:
        row = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "step": result.get("step", 0),
            "mode": result.get("mode", ""),
            "scheme": result.get("scheme", ""),
            "snr_db": result.get("snr_db", 0.0),
            "ber": result.get("ber", 0.0),
            "throughput_mbps": result.get("throughput", 0.0),
            "reward": result.get("reward", 0.0),
            "loss": result.get("loss", 0.0),
            "latency_ms": result.get("latency_ms", 0.0),
            "epsilon": result.get("epsilon", 0.0),
            "fading_model": fading_model,
            "confidence": result.get("confidence", 0.0),
        }
        self._writer.writerow(row)
        self._counter += 1
        if self._counter % 5 == 0:
            self._file.flush()

    def close(self) -> None:
        if not self._file.closed:
            self._file.flush()
            self._file.close()
