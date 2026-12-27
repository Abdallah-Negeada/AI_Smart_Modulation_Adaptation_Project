"""
Reinforcement learning agent for adaptive modulation.

The agent uses discretized Q-learning with replay memory. This keeps the
implementation portable and stable without depending on deep learning libraries.
"""

from __future__ import annotations

import pickle
from collections import deque
from pathlib import Path
from typing import Deque, Dict, Optional

import numpy as np

from config import (
    BATCH_SIZE,
    BER_ACCEPTABLE,
    MODELS_DIR,
    MODULATION_SCHEMES,
    REPLAY_BUFFER_SIZE,
    RL_DISCOUNT_FACTOR,
    RL_EPSILON_DECAY,
    RL_EPSILON_END,
    RL_EPSILON_START,
    RL_LEARNING_RATE,
)

SCHEME_LIST = list(MODULATION_SCHEMES.keys())


class RLAgent:
    """Discretized Q-learning agent with replay memory."""

    MODEL_PATH = Path(MODELS_DIR) / "rl_agent.pkl"

    def __init__(self, auto_load: bool = True, seed: int = 17) -> None:
        self.learning_rate = RL_LEARNING_RATE
        self.discount_factor = RL_DISCOUNT_FACTOR
        self.epsilon = RL_EPSILON_START
        self.epsilon_end = RL_EPSILON_END
        self.epsilon_decay = RL_EPSILON_DECAY
        self.replay_buffer: Deque[tuple[tuple[int, ...], int, float, tuple[int, ...], bool]] = deque(
            maxlen=REPLAY_BUFFER_SIZE
        )
        self.q_table: Dict[tuple[int, ...], np.ndarray] = {}
        self.rng = np.random.default_rng(seed)
        self.steps = 0
        self.learn_steps = 0
        self._dirty = False

        if auto_load:
            self._try_load()

    @staticmethod
    def _bin(value: float, start: float, stop: float, step: float) -> int:
        clipped = float(np.clip(value, start, stop))
        return int(round((clipped - start) / step))

    def _state_key(self, state) -> tuple[int, ...]:
        return (
            self._bin(state.snr_db, -5.0, 40.0, 2.0),
            self._bin(state.noise_power_dbm, -120.0, -70.0, 4.0),
            self._bin(state.interference_db, -120.0, -50.0, 4.0),
            self._bin(state.fading_gain_db, -20.0, 10.0, 2.0),
            self._bin(state.doppler_hz, 0.0, 1_000.0, 50.0),
        )

    def _ensure_state(self, state_key: tuple[int, ...]) -> np.ndarray:
        if state_key not in self.q_table:
            self.q_table[state_key] = np.zeros(len(SCHEME_LIST), dtype=np.float32)
        return self.q_table[state_key]

    def select_action(self, state, greedy: bool = False) -> str:
        state_key = self._state_key(state)
        q_values = self._ensure_state(state_key)
        explore = (not greedy) and (self.rng.random() < self.epsilon)
        if explore:
            action_index = int(self.rng.integers(0, len(SCHEME_LIST)))
        else:
            action_index = int(np.argmax(q_values))
        self.steps += 1
        return SCHEME_LIST[action_index]

    def remember(self, state, action: str, reward: float, next_state, done: bool) -> None:
        action_index = SCHEME_LIST.index(action)
        sample = (self._state_key(state), action_index, float(reward), self._state_key(next_state), bool(done))
        self.replay_buffer.append(sample)

    def learn(self) -> float:
        if len(self.replay_buffer) < max(12, BATCH_SIZE // 2):
            self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)
            return 0.0

        batch_size = min(BATCH_SIZE, len(self.replay_buffer))
        indices = self.rng.choice(len(self.replay_buffer), size=batch_size, replace=False)
        items = [self.replay_buffer[index] for index in indices]
        td_errors = []

        for state_key, action_index, reward, next_state_key, done in items:
            q_values = self._ensure_state(state_key)
            next_q_values = self._ensure_state(next_state_key)
            target = reward
            if not done:
                target += self.discount_factor * float(np.max(next_q_values))
            td_error = target - float(q_values[action_index])
            q_values[action_index] += self.learning_rate * td_error
            td_errors.append(td_error * td_error)

        self.learn_steps += 1
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)
        self._dirty = True
        if self.learn_steps % 250 == 0:
            self.save()
        return float(np.mean(td_errors)) if td_errors else 0.0

    def get_q_values(self, state) -> dict[str, float]:
        q_values = self._ensure_state(self._state_key(state))
        return {scheme: round(float(q_values[index]), 4) for index, scheme in enumerate(SCHEME_LIST)}

    def get_stats(self) -> dict[str, float]:
        return {
            "steps": self.steps,
            "learn_steps": self.learn_steps,
            "buffer_size": len(self.replay_buffer),
            "epsilon": round(float(self.epsilon), 5),
            "visited_states": len(self.q_table),
        }

    @staticmethod
    def compute_reward(ber: float, throughput: float, previous_scheme: str, new_scheme: str) -> float:
        throughput_term = throughput / 12.0
        ber_penalty = 45.0 * min(ber, 0.1)
        outage_penalty = 1.8 if ber > BER_ACCEPTABLE else 0.0
        switching_penalty = 0.18 if previous_scheme != new_scheme else 0.0
        reward = throughput_term - ber_penalty - outage_penalty - switching_penalty
        return round(float(reward), 4)

    def save(self) -> None:
        if not self._dirty:
            return
        Path(MODELS_DIR).mkdir(parents=True, exist_ok=True)
        payload = {
            "epsilon": self.epsilon,
            "steps": self.steps,
            "learn_steps": self.learn_steps,
            "q_table": self.q_table,
        }
        with self.MODEL_PATH.open("wb") as handle:
            pickle.dump(payload, handle)
        self._dirty = False

    def _try_load(self) -> None:
        if not self.MODEL_PATH.exists():
            return
        try:
            with self.MODEL_PATH.open("rb") as handle:
                payload = pickle.load(handle)
            self.epsilon = float(payload.get("epsilon", RL_EPSILON_START))
            self.steps = int(payload.get("steps", 0))
            self.learn_steps = int(payload.get("learn_steps", 0))
            loaded_table = payload.get("q_table", {})
            self.q_table = {
                tuple(key): np.asarray(value, dtype=np.float32) for key, value in loaded_table.items()
            }
        except Exception:
            self.q_table = {}
