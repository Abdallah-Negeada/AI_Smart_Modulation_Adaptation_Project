"""
Multi-layer perceptron for modulation scheme classification.

The implementation is intentionally NumPy-only so the project remains portable
and easy to run in restricted environments.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Optional

import numpy as np

from config import (
    BER_ACCEPTABLE,
    MODELS_DIR,
    MODULATION_SCHEMES,
    NN_BATCH_SIZE,
    NN_EPOCHS,
    NN_HIDDEN_LAYERS,
    NN_LEARNING_RATE,
    NN_REGULARIZATION,
)
from core.ber_calculator import BERCalculator
from core.channel_simulator import ChannelState

SCHEME_LIST = list(MODULATION_SCHEMES.keys())


class _NumpyMLP:
    """Small feedforward network with ReLU hidden layers and softmax output."""

    def __init__(self, input_dim: int, hidden_layers: list[int], output_dim: int, seed: int = 42) -> None:
        self.rng = np.random.default_rng(seed)
        layer_dims = [input_dim, *hidden_layers, output_dim]
        self.weights = []
        self.biases = []
        for in_dim, out_dim in zip(layer_dims[:-1], layer_dims[1:]):
            scale = np.sqrt(2.0 / max(in_dim, 1))
            self.weights.append((self.rng.normal(0.0, scale, size=(in_dim, out_dim))).astype(np.float32))
            self.biases.append(np.zeros((1, out_dim), dtype=np.float32))

    @staticmethod
    def _softmax(logits: np.ndarray) -> np.ndarray:
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exp_scores = np.exp(shifted)
        return exp_scores / np.sum(exp_scores, axis=1, keepdims=True)

    def forward(self, inputs: np.ndarray) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray]:
        activations = [inputs]
        pre_activations = []
        current = inputs

        for weight, bias in zip(self.weights[:-1], self.biases[:-1]):
            z_value = current @ weight + bias
            pre_activations.append(z_value)
            current = np.maximum(z_value, 0.0)
            activations.append(current)

        logits = current @ self.weights[-1] + self.biases[-1]
        probabilities = self._softmax(logits)
        pre_activations.append(logits)
        return activations, pre_activations, probabilities

    def fit(
        self,
        inputs: np.ndarray,
        targets: np.ndarray,
        epochs: int = NN_EPOCHS,
        batch_size: int = NN_BATCH_SIZE,
        learning_rate: float = NN_LEARNING_RATE,
        regularization: float = NN_REGULARIZATION,
    ) -> None:
        n_samples = inputs.shape[0]
        y_one_hot = np.eye(self.weights[-1].shape[1], dtype=np.float32)[targets]

        for _ in range(epochs):
            permutation = self.rng.permutation(n_samples)
            shuffled_x = inputs[permutation]
            shuffled_y = y_one_hot[permutation]

            for start in range(0, n_samples, batch_size):
                end = start + batch_size
                batch_x = shuffled_x[start:end]
                batch_y = shuffled_y[start:end]
                activations, pre_activations, probs = self.forward(batch_x)
                delta = (probs - batch_y) / max(len(batch_x), 1)

                grad_w = [np.zeros_like(weight) for weight in self.weights]
                grad_b = [np.zeros_like(bias) for bias in self.biases]

                grad_w[-1] = activations[-1].T @ delta + regularization * self.weights[-1]
                grad_b[-1] = np.sum(delta, axis=0, keepdims=True)

                backprop = delta
                for layer in range(len(self.weights) - 2, -1, -1):
                    backprop = (backprop @ self.weights[layer + 1].T) * (pre_activations[layer] > 0)
                    grad_w[layer] = activations[layer].T @ backprop + regularization * self.weights[layer]
                    grad_b[layer] = np.sum(backprop, axis=0, keepdims=True)

                for layer in range(len(self.weights)):
                    self.weights[layer] -= learning_rate * grad_w[layer]
                    self.biases[layer] -= learning_rate * grad_b[layer]

    def predict_proba(self, inputs: np.ndarray) -> np.ndarray:
        _, _, probabilities = self.forward(inputs)
        return probabilities

    def predict(self, inputs: np.ndarray) -> np.ndarray:
        probabilities = self.predict_proba(inputs)
        return np.argmax(probabilities, axis=1)


class ModulationNeuralNetwork:
    """Feedforward neural network for modulation scheme classification."""

    MODEL_PATH = Path(MODELS_DIR) / "nn_classifier.pkl"

    def __init__(self, auto_load: bool = True) -> None:
        self.model = _NumpyMLP(5, NN_HIDDEN_LAYERS, len(SCHEME_LIST))
        self.is_trained = False
        self.training_samples = 0
        self.feature_mean = np.zeros(5, dtype=np.float32)
        self.feature_std = np.ones(5, dtype=np.float32)
        self._rng = np.random.default_rng(0)
        self.calc = BERCalculator()

        if auto_load:
            self._try_load()

    @staticmethod
    def state_to_features(state: ChannelState) -> np.ndarray:
        return np.array(
            [
                state.snr_db,
                state.noise_power_dbm,
                state.interference_db,
                state.fading_gain_db,
                state.doppler_hz,
            ],
            dtype=np.float32,
        )

    def _normalize(self, inputs: np.ndarray) -> np.ndarray:
        return (inputs - self.feature_mean) / self.feature_std

    def _label_state(self, state: ChannelState, fading_model: str) -> str:
        effective_snr = state.snr_db
        effective_snr -= max(0.0, state.interference_db + 96.0) * 0.09
        effective_snr -= max(0.0, state.noise_power_dbm + 98.0) * 0.10
        effective_snr -= min(state.doppler_hz / 180.0, 4.0)
        effective_snr += 0.18 * state.fading_gain_db

        best_scheme = "BPSK"
        best_score = -1e9
        for scheme in SCHEME_LIST:
            ber = self.calc.compute_ber(scheme, effective_snr, fading_model)
            throughput = self.calc.compute_throughput(scheme, effective_snr, ber)
            feasibility_bonus = 8.0 if ber <= BER_ACCEPTABLE else -12.0
            score = throughput + feasibility_bonus - 25_000.0 * ber
            if score > best_score:
                best_score = score
                best_scheme = scheme
        return best_scheme

    def train_from_simulation(self, n_samples: int = 4_000, callback: Optional[callable] = None) -> None:
        fading_models = ["AWGN", "Rayleigh", "Rician", "Nakagami"]
        features = []
        labels = []

        for _ in range(n_samples):
            state = ChannelState(
                snr_db=float(self._rng.uniform(-5, 40)),
                noise_power_dbm=float(self._rng.uniform(-110, -82)),
                interference_db=float(self._rng.uniform(-118, -60)),
                fading_gain_db=float(self._rng.uniform(-16, 6)),
                doppler_hz=float(self._rng.uniform(0, 500)),
            )
            fading_model = str(self._rng.choice(fading_models))
            label = self._label_state(state, fading_model)
            features.append(self.state_to_features(state))
            labels.append(SCHEME_LIST.index(label))

        x_train = np.asarray(features, dtype=np.float32)
        y_train = np.asarray(labels, dtype=np.int32)
        self.feature_mean = x_train.mean(axis=0)
        self.feature_std = x_train.std(axis=0) + 1e-6
        x_train = self._normalize(x_train)

        if callback:
            callback("Training neural network...")
        self.model.fit(x_train, y_train)
        self.is_trained = True
        self.training_samples = int(n_samples)
        self._save()

    def predict(self, state: ChannelState) -> str:
        if not self.is_trained:
            return "BPSK"
        features = self._normalize(self.state_to_features(state).reshape(1, -1))
        index = int(self.model.predict(features)[0])
        return SCHEME_LIST[min(index, len(SCHEME_LIST) - 1)]

    def predict_proba(self, state: ChannelState) -> dict[str, float]:
        if not self.is_trained:
            uniform = round(1.0 / len(SCHEME_LIST), 4)
            return {scheme: uniform for scheme in SCHEME_LIST}
        features = self._normalize(self.state_to_features(state).reshape(1, -1))
        probabilities = self.model.predict_proba(features)[0]
        return {scheme: round(float(probabilities[index]), 4) for index, scheme in enumerate(SCHEME_LIST)}

    def get_accuracy(self, n_test: int = 500) -> float:
        if not self.is_trained:
            return 0.0

        fading_models = ["AWGN", "Rayleigh", "Rician", "Nakagami"]
        correct = 0
        for _ in range(n_test):
            state = ChannelState(
                snr_db=float(self._rng.uniform(-5, 40)),
                noise_power_dbm=float(self._rng.uniform(-110, -82)),
                interference_db=float(self._rng.uniform(-118, -60)),
                fading_gain_db=float(self._rng.uniform(-16, 6)),
                doppler_hz=float(self._rng.uniform(0, 500)),
            )
            fading_model = str(self._rng.choice(fading_models))
            target = self._label_state(state, fading_model)
            if self.predict(state) == target:
                correct += 1
        return correct / max(n_test, 1)

    def _save(self) -> None:
        Path(MODELS_DIR).mkdir(parents=True, exist_ok=True)
        payload = {
            "weights": self.model.weights,
            "biases": self.model.biases,
            "feature_mean": self.feature_mean,
            "feature_std": self.feature_std,
            "training_samples": self.training_samples,
        }
        with self.MODEL_PATH.open("wb") as handle:
            pickle.dump(payload, handle)

    def _try_load(self) -> None:
        if not self.MODEL_PATH.exists():
            return
        try:
            with self.MODEL_PATH.open("rb") as handle:
                payload = pickle.load(handle)
            self.model.weights = [np.asarray(weight, dtype=np.float32) for weight in payload["weights"]]
            self.model.biases = [np.asarray(bias, dtype=np.float32) for bias in payload["biases"]]
            self.feature_mean = np.asarray(payload["feature_mean"], dtype=np.float32)
            self.feature_std = np.asarray(payload["feature_std"], dtype=np.float32)
            self.training_samples = int(payload.get("training_samples", 0))
            self.is_trained = True
        except Exception:
            self.is_trained = False
