import numpy as np
from model_pipeline import train_model


def test_train_model():
    X_train = np.array([
        [1, 2],
        [2, 3],
        [3, 4],
        [4, 5]
    ])

    y_train = np.array([0, 0, 1, 1])

    model = train_model(X_train, y_train)

    assert model is not None
    assert hasattr(model, "predict")

    predictions = model.predict(X_train)

    assert len(predictions) == len(y_train)
