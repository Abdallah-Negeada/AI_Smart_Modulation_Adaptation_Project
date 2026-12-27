"""
Theoretical BER and throughput calculations for each modulation scheme.
"""

from __future__ import annotations

import math
from typing import Dict

import numpy as np

from config import BER_ACCEPTABLE, CHANNEL_BANDWIDTH_HZ, MODULATION_SCHEMES


class BERCalculator:
    """Compute approximate BER and throughput for standard modulation schemes."""

    @staticmethod
    def ber_bpsk(snr_db: float, fading: bool = False) -> float:
        snr = max(1e-12, 10 ** (snr_db / 10))
        if fading:
            return float(0.5 * (1.0 - math.sqrt(snr / (1.0 + snr))))
        return float(0.5 * math.erfc(math.sqrt(snr)))

    @staticmethod
    def ber_qpsk(snr_db: float, fading: bool = False) -> float:
        snr = max(1e-12, 10 ** (snr_db / 10))
        if fading:
            gamma = snr / 2.0
            return float(0.5 * (1.0 - math.sqrt(gamma / (1.0 + gamma))))
        return float(0.5 * math.erfc(math.sqrt(snr / 2.0)))

    @staticmethod
    def ber_8psk(snr_db: float, fading: bool = False) -> float:
        snr = max(1e-12, 10 ** (snr_db / 10))
        awgn = (2.0 / 3.0) * 0.5 * math.erfc(math.sqrt(snr) * math.sin(math.pi / 8.0))
        if fading:
            awgn = 0.5 * (1.0 - math.sqrt((0.75 * snr) / (1.0 + 0.75 * snr)))
        return float(np.clip(awgn, 1e-12, 0.5))

    @staticmethod
    def ber_mqam(modulation_order: int, snr_db: float, fading: bool = False) -> float:
        """Generic square M-QAM BER approximation."""
        snr = max(1e-12, 10 ** (snr_db / 10))
        sqrt_m = math.sqrt(modulation_order)
        bits_per_symbol = math.log2(modulation_order)
        q_term = math.sqrt((3.0 * snr) / (2.0 * (modulation_order - 1)))
        awgn = (4.0 / bits_per_symbol) * (1.0 - 1.0 / sqrt_m) * 0.5 * math.erfc(q_term)

        if fading:
            gamma = (3.0 * snr) / (2.0 * (modulation_order - 1))
            rayleigh_component = 0.5 * (1.0 - math.sqrt(gamma / (1.0 + gamma)))
            awgn = max(awgn, (4.0 / bits_per_symbol) * (1.0 - 1.0 / sqrt_m) * rayleigh_component)

        return float(np.clip(awgn, 1e-12, 0.5))

    def compute_ber(self, scheme: str, snr_db: float, fading_model: str = "AWGN") -> float:
        fading = fading_model != "AWGN"
        if scheme == "BPSK":
            return self.ber_bpsk(snr_db, fading)
        if scheme == "QPSK":
            return self.ber_qpsk(snr_db, fading)
        if scheme == "8PSK":
            return self.ber_8psk(snr_db, fading)
        if scheme == "16QAM":
            return self.ber_mqam(16, snr_db, fading)
        if scheme == "64QAM":
            return self.ber_mqam(64, snr_db, fading)
        if scheme == "256QAM":
            return self.ber_mqam(256, snr_db, fading)
        return 0.5

    def compute_throughput(
        self,
        scheme: str,
        snr_db: float,
        ber: float,
        bandwidth_hz: float = CHANNEL_BANDWIDTH_HZ,
    ) -> float:
        """
        Effective throughput in Mbps.

        The model combines spectral efficiency, coding rate, and packet success.
        """
        info = MODULATION_SCHEMES.get(scheme)
        if info is None:
            return 0.0

        bits_per_symbol = info["bits_per_symbol"]
        coding_rate = {
            1: 0.95,
            2: 0.82,
            3: 0.72,
            4: 0.64,
            6: 0.50,
            8: 0.38,
        }.get(bits_per_symbol, 0.5)

        snr_margin = float(np.clip((snr_db + 5.0) / 45.0, 0.0, 1.0))
        packet_bits = 1200
        packet_success_rate = max(0.0, (1.0 - min(ber, 0.2)) ** packet_bits)
        link_efficiency = bits_per_symbol * coding_rate * (0.65 + 0.35 * snr_margin)
        throughput_bps = bandwidth_hz * link_efficiency * packet_success_rate
        return round(float(throughput_bps / 1e6), 3)

    def compute_snr_required(self, scheme: str, target_ber: float = BER_ACCEPTABLE) -> float:
        """Binary search for the SNR needed to achieve a target BER."""
        lo, hi = -5.0, 50.0
        for _ in range(60):
            mid = (lo + hi) / 2.0
            if self.compute_ber(scheme, mid) <= target_ber:
                hi = mid
            else:
                lo = mid
        return round(hi, 2)

    def all_schemes_report(self, snr_db: float, fading_model: str = "AWGN") -> Dict[str, Dict[str, float]]:
        report: Dict[str, Dict[str, float]] = {}
        for scheme, info in MODULATION_SCHEMES.items():
            ber = self.compute_ber(scheme, snr_db, fading_model)
            throughput = self.compute_throughput(scheme, snr_db, ber)
            report[scheme] = {
                "ber": ber,
                "throughput": throughput,
                "bits_per_symbol": info["bits_per_symbol"],
            }
        return report

    def snr_gain_db(self, scheme1: str, scheme2: str, target_ber: float = BER_ACCEPTABLE) -> float:
        return round(
            self.compute_snr_required(scheme2, target_ber)
            - self.compute_snr_required(scheme1, target_ber),
            2,
        )
