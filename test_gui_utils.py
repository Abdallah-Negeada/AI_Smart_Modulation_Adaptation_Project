from __future__ import annotations

import csv
import tkinter as tk
import unittest

from gui.main_window import ModulationApp
from utils.data_logger import DataLogger


class GUIAndUtilsTests(unittest.TestCase):
    def test_data_logger_writes_csv(self) -> None:
        logger = DataLogger()
        logger.log(
            {
                "step": 1,
                "mode": "AI",
                "scheme": "QPSK",
                "snr_db": 10.0,
                "ber": 1e-4,
                "throughput": 12.5,
                "reward": 0.7,
                "loss": 0.2,
                "latency_ms": 2.5,
                "epsilon": 0.8,
                "confidence": 0.6,
            },
            "Rayleigh",
        )
        logger.close()
        with logger.path.open("r", encoding="utf-8") as handle:
            rows = list(csv.reader(handle))
        self.assertGreaterEqual(len(rows), 2)

    def test_gui_initialization_smoke(self) -> None:
        try:
            root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(f"Tk not available in this environment: {exc}")
            return
        root.withdraw()
        app = ModulationApp(root, auto_train=False)
        root.update_idletasks()
        app._on_close()


if __name__ == "__main__":
    unittest.main()
