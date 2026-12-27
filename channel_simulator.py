"""
Simulates realistic wireless channel conditions including:
  - AWGN, Rayleigh, Rician, and Nakagami fading
  - Path loss, shadowing, and Doppler effects
  - Dynamic SNR, interference, and noise generation
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from config import (
    CHANNEL_BANDWIDTH_HZ,
    DEFAULT_FADING,
    FADING_MODELS,
    NOISE_FIGURE_DB,
    THERMAL_NOISE_DBM,
)


def _dbm_to_mw(value_dbm: float) -> float:
    return 10 ** (value_dbm / 10)


def _mw_to_dbm(value_mw: float) -> float:
    return 10 * np.log10(max(value_mw, 1e-12))


@dataclass(slots=True)
class ChannelState:
    """Complete snapshot of channel conditions at a given time."""

    snr_db: float = 20.0
    noise_power_dbm: float = -90.0
    interference_db: float = -100.0
    path_loss_db: float = 80.0
    fading_gain_db: float = 0.0
    doppler_hz: float = 0.0
    coherence_bw_hz: float = 1e6
    delay_spread_ns: float = 50.0
    timestamp: float = 0.0

    @property
    def snr_linear(self) -> float:
        return 10 ** (self.snr_db / 10)

    @property
    def quality_score(self) -> float:
        """Normalized 0-1 quality score."""
        return float(np.clip((self.snr_db + 5.0) / 45.0, 0.0, 1.0))


class ChannelSimulator:
    """
    Physics-inspired wireless channel simulator.

    The implementation is designed for repeatable research-style demos rather
    than strict standards compliance. It combines large-scale and small-scale
    effects to generate realistic operating conditions for adaptive modulation.
    """

    def __init__(
        self,
        fading_model: str = DEFAULT_FADING,
        center_freq_ghz: float = 3.5,
        tx_power_dbm: float = 23.0,
        distance_m: float = 200.0,
        mobility_kmh: float = 30.0,
        rician_k_db: float = 6.0,
        nakagami_m: float = 2.0,
        seed: Optional[int] = None,
    ) -> None:
        self.fading_model = fading_model if fading_model in FADING_MODELS else DEFAULT_FADING
        self.center_freq_ghz = float(center_freq_ghz)
        self.tx_power_dbm = float(tx_power_dbm)
        self.distance_m = float(distance_m)
        self.mobility_kmh = float(mobility_kmh)
        self.rician_k_db = float(rician_k_db)
        self.nakagami_m = float(nakagami_m)

        self._rng = np.random.default_rng(seed)
        self._time = 0.0
        self._dt = 0.1

        self._shadowing_db = 0.0
        self._shadow_sigma = 6.0
        self._shadow_corr = 0.96

        self._n_interferers = 3
        self._interferer_levels_dbm = self._rng.uniform(-102, -88, self._n_interferers)

        self._manual_snr_db: Optional[float] = None
        self._burst_level_dbm = -120.0
        self._burst_steps_remaining = 0

        self.state = ChannelState()
        self._update_state()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def step(self) -> ChannelState:
        """Advance simulation by one time step and return the new state."""
        self._time += self._dt
        self._update_state()
        return self.state

    def set_distance(self, distance_m: float) -> None:
        self.distance_m = float(np.clip(distance_m, 10.0, 5_000.0))

    def set_mobility(self, kmh: float) -> None:
        self.mobility_kmh = float(np.clip(kmh, 0.0, 350.0))

    def set_fading_model(self, model: str) -> None:
        if model in FADING_MODELS:
            self.fading_model = model

    def set_tx_power(self, dbm: float) -> None:
        self.tx_power_dbm = float(np.clip(dbm, 0.0, 46.0))

    def inject_interference(self, level_dbm: float, duration_steps: int = 10) -> None:
        """Inject a temporary interference burst."""
        self._burst_level_dbm = float(np.clip(level_dbm, -120.0, -35.0))
        self._burst_steps_remaining = max(1, int(duration_steps))

    def set_snr_manual(self, snr_db: float) -> None:
        """Force a specific SNR while keeping the rest of the channel state live."""
        self._manual_snr_db = float(np.clip(snr_db, -5.0, 40.0))

    def clear_snr_manual(self) -> None:
        self._manual_snr_db = None

    # ------------------------------------------------------------------
    # Internal channel physics
    # ------------------------------------------------------------------

    def _free_space_path_loss_db(self) -> float:
        freq_hz = self.center_freq_ghz * 1e9
        c = 3e8
        loss = 20 * np.log10(4 * np.pi * max(self.distance_m, 1.0) * freq_hz / c)
        return float(max(loss, 0.0))

    def _shadowing_db_step(self) -> float:
        white = self._rng.normal(0.0, self._shadow_sigma * np.sqrt(1 - self._shadow_corr**2))
        self._shadowing_db = self._shadow_corr * self._shadowing_db + white
        return float(self._shadowing_db)

    def _fading_gain_db(self) -> float:
        if self.fading_model == "AWGN":
            return 0.0

        if self.fading_model == "Rayleigh":
            h = self._rng.normal(0, 1 / np.sqrt(2)) + 1j * self._rng.normal(0, 1 / np.sqrt(2))
            return float(10 * np.log10(np.abs(h) ** 2 + 1e-12))

        if self.fading_model == "Rician":
            k_linear = 10 ** (self.rician_k_db / 10)
            dominant = np.sqrt(k_linear / (k_linear + 1))
            sigma = np.sqrt(1 / (2 * (k_linear + 1)))
            h = (dominant + self._rng.normal(0, sigma)) + 1j * self._rng.normal(0, sigma)
            return float(10 * np.log10(np.abs(h) ** 2 + 1e-12))

        if self.fading_model == "Nakagami":
            m_param = max(0.5, self.nakagami_m)
            power = self._rng.gamma(shape=m_param, scale=1.0 / m_param)
            return float(10 * np.log10(power + 1e-12))

        return 0.0

    def _interference_dbm(self) -> float:
        delta = self._rng.normal(0, 0.8, self._n_interferers)
        self._interferer_levels_dbm = np.clip(self._interferer_levels_dbm + delta, -110.0, -72.0)

        total_mw = np.sum([_dbm_to_mw(level) for level in self._interferer_levels_dbm])
        if self._burst_steps_remaining > 0:
            total_mw += _dbm_to_mw(self._burst_level_dbm)
            self._burst_steps_remaining -= 1

        return float(_mw_to_dbm(total_mw))

    def _doppler_hz(self) -> float:
        v_ms = self.mobility_kmh / 3.6
        carrier_hz = self.center_freq_ghz * 1e9
        return float(v_ms * carrier_hz / 3e8)

    def _delay_spread_ns(self) -> float:
        base = {"AWGN": 25.0, "Rayleigh": 85.0, "Rician": 65.0, "Nakagami": 95.0}.get(
            self.fading_model, 70.0
        )
        mobility_factor = min(self.mobility_kmh / 180.0, 1.0)
        variation = self._rng.normal(0.0, 8.0)
        return float(np.clip(base + mobility_factor * 45.0 + variation, 20.0, 220.0))

    def _coherence_bw_hz(self, delay_spread_ns: float) -> float:
        delay_spread_s = max(delay_spread_ns * 1e-9, 1e-9)
        return float(1.0 / (5.0 * delay_spread_s))

    def _update_state(self) -> None:
        path_loss_db = self._free_space_path_loss_db()
        shadow_db = self._shadowing_db_step()
        fading_gain_db = self._fading_gain_db()
        delay_spread_ns = self._delay_spread_ns()
        coherence_bw_hz = self._coherence_bw_hz(delay_spread_ns)
        doppler_hz = self._doppler_hz()

        noise_power_dbm = THERMAL_NOISE_DBM + NOISE_FIGURE_DB + 10 * np.log10(CHANNEL_BANDWIDTH_HZ)
        interference_dbm = self._interference_dbm()
        rx_power_dbm = self.tx_power_dbm - path_loss_db - shadow_db + fading_gain_db

        effective_floor_mw = _dbm_to_mw(noise_power_dbm) + _dbm_to_mw(interference_dbm)
        sinr_db = rx_power_dbm - _mw_to_dbm(effective_floor_mw)
        sinr_db += self._rng.normal(0, 0.35)
        sinr_db = float(np.clip(sinr_db, -5.0, 40.0))

        if self._manual_snr_db is not None:
            sinr_db = float(self._manual_snr_db)

        self.state = ChannelState(
            snr_db=round(sinr_db, 2),
            noise_power_dbm=round(float(noise_power_dbm), 2),
            interference_db=round(float(interference_dbm), 2),
            path_loss_db=round(float(path_loss_db + shadow_db), 2),
            fading_gain_db=round(float(fading_gain_db), 2),
            doppler_hz=round(float(doppler_hz), 2),
            coherence_bw_hz=round(float(coherence_bw_hz), 2),
            delay_spread_ns=round(float(delay_spread_ns), 2),
            timestamp=round(float(self._time), 2),
        )
