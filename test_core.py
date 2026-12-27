from __future__ import annotations

import unittest

from core.ber_calculator import BERCalculator
from core.channel_simulator import ChannelSimulator, ChannelState
from core.modulation_selector import TraditionalSelector


class CoreModuleTests(unittest.TestCase):
    def test_channel_state_ranges(self) -> None:
        simulator = ChannelSimulator(seed=42)
        state = simulator.step()
        self.assertGreaterEqual(state.snr_db, -5.0)
        self.assertLessEqual(state.snr_db, 40.0)
        self.assertGreater(state.coherence_bw_hz, 0.0)
        self.assertGreater(state.delay_spread_ns, 0.0)

    def test_manual_snr_override(self) -> None:
        simulator = ChannelSimulator(seed=1)
        simulator.set_snr_manual(12.5)
        state = simulator.step()
        self.assertAlmostEqual(state.snr_db, 12.5, places=1)
        simulator.clear_snr_manual()
        state = simulator.step()
        self.assertNotAlmostEqual(state.snr_db, 12.5, places=1)

    def test_ber_monotonicity(self) -> None:
        calculator = BERCalculator()
        ber_low = calculator.compute_ber("QPSK", 0.0)
        ber_high = calculator.compute_ber("QPSK", 10.0)
        self.assertGreater(ber_low, ber_high)

    def test_throughput_increases_for_good_snr(self) -> None:
        calculator = BERCalculator()
        good_ber = calculator.compute_ber("64QAM", 28.0)
        bad_ber = calculator.compute_ber("BPSK", 4.0)
        tp_high = calculator.compute_throughput("64QAM", 28.0, good_ber)
        tp_low = calculator.compute_throughput("BPSK", 4.0, bad_ber)
        self.assertGreater(tp_high, tp_low)

    def test_traditional_selector_thresholds(self) -> None:
        selector = TraditionalSelector()
        self.assertEqual(selector.preview(ChannelState(snr_db=4.0)), "BPSK")
        self.assertEqual(selector.preview(ChannelState(snr_db=8.0)), "QPSK")
        self.assertEqual(selector.preview(ChannelState(snr_db=13.0)), "8PSK")
        self.assertEqual(selector.preview(ChannelState(snr_db=18.0)), "16QAM")
        self.assertEqual(selector.preview(ChannelState(snr_db=24.0)), "64QAM")
        self.assertEqual(selector.preview(ChannelState(snr_db=35.0)), "256QAM")


if __name__ == "__main__":
    unittest.main()
