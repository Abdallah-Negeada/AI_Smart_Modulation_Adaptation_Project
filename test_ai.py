from __future__ import annotations

import unittest

from ai.decision_engine import DecisionEngine
from ai.neural_network import ModulationNeuralNetwork
from ai.rl_agent import RLAgent
from core.channel_simulator import ChannelState


class AIModuleTests(unittest.TestCase):
    def test_neural_network_training_and_probabilities(self) -> None:
        network = ModulationNeuralNetwork(auto_load=False)
        network.train_from_simulation(n_samples=600)
        state = ChannelState(snr_db=18.0, noise_power_dbm=-95.0, interference_db=-100.0, fading_gain_db=-2.0, doppler_hz=50.0)
        probabilities = network.predict_proba(state)
        self.assertTrue(network.is_trained)
        self.assertEqual(len(probabilities), 6)
        self.assertAlmostEqual(sum(probabilities.values()), 1.0, places=2)

    def test_rl_agent_learning_cycle(self) -> None:
        agent = RLAgent(auto_load=False)
        state_a = ChannelState(snr_db=12.0, noise_power_dbm=-94.0, interference_db=-96.0, fading_gain_db=-1.0, doppler_hz=20.0)
        state_b = ChannelState(snr_db=18.0, noise_power_dbm=-94.0, interference_db=-98.0, fading_gain_db=1.0, doppler_hz=10.0)
        action = agent.select_action(state_a)
        agent.remember(state_a, action, 1.2, state_b, False)
        for _ in range(20):
            agent.remember(state_a, action, 0.8, state_b, False)
        loss = agent.learn()
        q_values = agent.get_q_values(state_a)
        self.assertIn(action, q_values)
        self.assertGreaterEqual(loss, 0.0)

    def test_decision_engine_output(self) -> None:
        engine = DecisionEngine(auto_load=False)
        engine.train_nn(n_samples=800)
        state = ChannelState(snr_db=22.0, noise_power_dbm=-95.0, interference_db=-102.0, fading_gain_db=0.5, doppler_hz=35.0)
        result = engine.decide(state, "Rayleigh")
        self.assertIn(result["scheme"], ("BPSK", "QPSK", "8PSK", "16QAM", "64QAM", "256QAM"))
        self.assertIn("throughput", result)
        self.assertIn("ber", result)
        self.assertGreaterEqual(result["confidence"], 0.0)


if __name__ == "__main__":
    unittest.main()
