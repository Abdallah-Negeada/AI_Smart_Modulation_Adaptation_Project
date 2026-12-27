"""
Master decision engine that fuses outputs from:
  1. Neural network classifier
  2. Reinforcement learning agent
  3. Rule-based fallback
"""

from __future__ import annotations

import time

import numpy as np

from ai.neural_network import ModulationNeuralNetwork, SCHEME_LIST
from ai.rl_agent import RLAgent
from config import BER_ACCEPTABLE, MODULATION_SCHEMES
from core.ber_calculator import BERCalculator
from core.modulation_selector import TraditionalSelector


class DecisionEngine:
    """Intelligent modulation decision engine with fusion and online learning."""

    NN_WEIGHT = 0.45
    RL_WEIGHT = 0.40
    RULE_WEIGHT = 0.15

    def __init__(self, auto_load: bool = True) -> None:
        self.nn = ModulationNeuralNetwork(auto_load=auto_load)
        self.rl = RLAgent(auto_load=auto_load)
        self.rules = TraditionalSelector()
        self.calc = BERCalculator()

        self._prev_scheme = "BPSK"
        self._prev_state = None
        self._step_count = 0
        self._nn_weight = self.NN_WEIGHT
        self._rl_weight = self.RL_WEIGHT
        self._rule_weight = self.RULE_WEIGHT

        self.decision_history: list[dict] = []
        self.reward_history: list[float] = []
        self.mode = "AI"

    def set_mode(self, mode: str) -> None:
        allowed = ("AI", "Traditional", "RL-Only", "NN-Only")
        if mode in allowed:
            self.mode = mode

    def train_nn(self, n_samples: int = 4_000, callback=None) -> None:
        if callback:
            callback("Preparing AI training dataset...")
        self.nn.train_from_simulation(n_samples=n_samples, callback=callback)
        if callback:
            callback(f"Neural network ready - accuracy: {self.nn.get_accuracy():.1%}")

    def get_all_metrics(self, state, fading_model: str) -> dict:
        return self.calc.all_schemes_report(state.snr_db, fading_model)

    def get_rl_stats(self) -> dict:
        return self.rl.get_stats()

    def reset_rl(self) -> None:
        self.rl = RLAgent(auto_load=False)

    def decide(self, state, fading_model: str = "Rayleigh") -> dict:
        start = time.perf_counter()

        if self.mode == "Traditional":
            scheme = self.rules.select(state)
        elif self.mode == "RL-Only":
            scheme = self.rl.select_action(state, greedy=True)
        elif self.mode == "NN-Only":
            scheme = self.nn.predict(state)
        else:
            scheme = self._ai_fusion(state, fading_model)

        ber = self.calc.compute_ber(scheme, state.snr_db, fading_model)
        throughput = self.calc.compute_throughput(scheme, state.snr_db, ber)

        if self.mode in ("AI", "RL-Only") and self._prev_state is not None:
            reward = RLAgent.compute_reward(ber, throughput, self._prev_scheme, scheme)
            self.rl.remember(self._prev_state, self._prev_scheme, reward, state, False)
            loss = self.rl.learn()
            self.reward_history.append(reward)
        else:
            reward = 0.0
            loss = 0.0

        nn_proba = self.nn.predict_proba(state) if self.mode in ("AI", "NN-Only") else {}
        q_values = self.rl.get_q_values(state) if self.mode in ("AI", "RL-Only") else {}
        confidence = max(nn_proba.values()) if nn_proba else 0.5

        self._prev_scheme = scheme
        self._prev_state = state
        self._step_count += 1

        result = {
            "scheme": scheme,
            "ber": ber,
            "throughput": throughput,
            "reward": reward,
            "loss": loss,
            "nn_proba": nn_proba,
            "q_values": q_values,
            "snr_db": state.snr_db,
            "latency_ms": round((time.perf_counter() - start) * 1000, 3),
            "step": self._step_count,
            "epsilon": self.rl.epsilon,
            "mode": self.mode,
            "confidence": round(float(confidence), 4),
        }
        self.decision_history.append(result)
        if len(self.decision_history) > 500:
            self.decision_history.pop(0)
        return result

    def _ai_fusion(self, state, fading_model: str) -> str:
        scores = {scheme: 0.0 for scheme in SCHEME_LIST}
        nn_proba = self.nn.predict_proba(state)

        if not self.nn.is_trained:
            self._nn_weight = 0.15
            self._rl_weight = 0.45
            self._rule_weight = 0.40
        else:
            self._nn_weight = self.NN_WEIGHT
            self._rl_weight = self.RL_WEIGHT
            self._rule_weight = self.RULE_WEIGHT

        for scheme, probability in nn_proba.items():
            scores[scheme] += self._nn_weight * probability

        q_values_dict = self.rl.get_q_values(state)
        q_values = np.array([q_values_dict.get(scheme, 0.0) for scheme in SCHEME_LIST], dtype=np.float32)
        q_shifted = q_values - np.max(q_values)
        q_softmax = np.exp(q_shifted) / np.sum(np.exp(q_shifted) + 1e-9)
        for index, scheme in enumerate(SCHEME_LIST):
            scores[scheme] += self._rl_weight * float(q_softmax[index])

        rule_choice = self.rules.preview(state)
        scores[rule_choice] += self._rule_weight

        feasible = []
        for scheme in SCHEME_LIST:
            ber = self.calc.compute_ber(scheme, state.snr_db, fading_model)
            throughput = self.calc.compute_throughput(scheme, state.snr_db, ber)
            if ber <= 1e-2:
                utility = scores[scheme] + throughput / 100.0 - ber * 100.0
                feasible.append((utility, scheme))

        if not feasible:
            return "BPSK"

        feasible.sort(key=lambda item: item[0], reverse=True)
        best_scheme = feasible[0][1]

        if self.calc.compute_ber(best_scheme, state.snr_db, fading_model) > BER_ACCEPTABLE:
            for candidate in feasible:
                if self.calc.compute_ber(candidate[1], state.snr_db, fading_model) <= BER_ACCEPTABLE:
                    return candidate[1]
        return best_scheme
