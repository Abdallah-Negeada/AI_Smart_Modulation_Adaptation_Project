"""
Traditional (rule-based) modulation selector used as a baseline comparison
against the AI-driven approach.
"""

from __future__ import annotations

from config import MODULATION_SCHEMES
from core.channel_simulator import ChannelState


class TraditionalSelector:
    """
    Deterministic SNR-threshold modulation selector.

    Decision table:
      SNR < 6 dB   -> BPSK
      SNR < 10 dB  -> QPSK
      SNR < 14 dB  -> 8PSK
      SNR < 20 dB  -> 16QAM
      SNR < 28 dB  -> 64QAM
      SNR >= 28 dB -> 256QAM
    """

    THRESHOLDS = [
        (6.0, "BPSK"),
        (10.0, "QPSK"),
        (14.0, "8PSK"),
        (20.0, "16QAM"),
        (28.0, "64QAM"),
        (999.0, "256QAM"),
    ]

    def __init__(self) -> None:
        self.decision_count = {scheme: 0 for scheme in MODULATION_SCHEMES}
        self.total_decisions = 0

    def preview(self, state: ChannelState) -> str:
        snr = state.snr_db
        for threshold, scheme in self.THRESHOLDS:
            if snr < threshold:
                return scheme
        return "256QAM"

    def select(self, state: ChannelState) -> str:
        scheme = self.preview(state)
        self._record(scheme)
        return scheme

    def _record(self, scheme: str) -> None:
        self.decision_count[scheme] += 1
        self.total_decisions += 1

    def get_statistics(self) -> dict[str, float]:
        if self.total_decisions == 0:
            return {}
        return {scheme: count / self.total_decisions for scheme, count in self.decision_count.items()}

    def reset(self) -> None:
        self.decision_count = {scheme: 0 for scheme in MODULATION_SCHEMES}
        self.total_decisions = 0
