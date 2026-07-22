import numpy as np

from regime_lob.models import TCNClassifier, make_sequences, predict_tcn


def test_sequence_shape_and_probabilities():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(100, 6)).astype(np.float32)
    seq = make_sequences(x, np.arange(20, 30), length=16)
    assert seq.shape == (10, 16, 6)
    probabilities = predict_tcn(TCNClassifier(6, channels=8), seq)
    assert probabilities.shape == (10, 3)
    assert np.allclose(probabilities.sum(axis=1), 1.0)

