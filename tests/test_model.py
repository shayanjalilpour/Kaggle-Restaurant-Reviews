"""Tests for src/image_classifier.py — model architecture only (no training)."""

import pytest

# Import lazily so the test file itself can be collected even if TF is absent
tensorflow = pytest.importorskip("tensorflow")


from src.image_classifier import build_model


class TestBuildModel:
    def test_model_is_not_none(self):
        model = build_model()
        assert model is not None

    def test_output_shape(self):
        model = build_model(input_shape=(224, 224, 3))
        assert model.output_shape == (None, 1)

    def test_input_shape(self):
        model = build_model(input_shape=(224, 224, 3))
        assert model.input_shape == (None, 224, 224, 3)

    def test_custom_input_shape(self):
        model = build_model(input_shape=(128, 128, 3))
        assert model.input_shape == (None, 128, 128, 3)

    def test_layer_count(self):
        model = build_model()
        # 4×(Conv2D + MaxPooling2D) + Flatten + Dense + Dropout + Dense = 12
        # (Input() passed to Sequential is not stored as a layer in model.layers)
        assert len(model.layers) == 12

    def test_loss_is_binary_crossentropy(self):
        model = build_model()
        assert model.loss == "binary_crossentropy"

    def test_output_activation_is_sigmoid(self):
        model = build_model()
        last_layer = model.layers[-1]
        assert last_layer.activation.__name__ == "sigmoid"

    def test_custom_learning_rate(self):
        lr = 0.0005
        model = build_model(learning_rate=lr)
        actual_lr = float(model.optimizer.learning_rate)
        assert abs(actual_lr - lr) < 1e-9

    def test_default_learning_rate(self):
        model = build_model()
        assert abs(float(model.optimizer.learning_rate) - 0.001) < 1e-9

    def test_metrics_include_accuracy(self):
        import numpy as np

        model = build_model()
        x = np.zeros((2, 224, 224, 3), dtype=np.float32)
        y = np.array([0, 1], dtype=np.float32)
        result = model.train_on_batch(x, y, return_dict=True)
        assert "accuracy" in result
