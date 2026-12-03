"""Feed-forward neural network for precipitation-class prediction."""

import os

from tensorflow.keras import callbacks, layers, models, optimizers


class MLPNowcaster:
    """Build, train, evaluate, save, and load an MLP classifier."""

    def __init__(
        self,
        input_size: int,
        n_classes: int,
        hidden_units: int,
        learning_rate: float,
    ):
        self.model = models.Sequential(
            [
                layers.Input(shape=(input_size,)),
                layers.Dense(hidden_units, activation="tanh"),
                layers.Dense(n_classes, activation="softmax"),
            ]
        )
        self.model.compile(
            optimizer=optimizers.Adam(learning_rate=learning_rate),
            loss="sparse_categorical_crossentropy",
            metrics=["sparse_categorical_accuracy"],
        )

    def fit(
        self,
        X_train,
        y_train,
        X_validation,
        y_validation,
        epochs: int,
        batch_size: int,
        patience: int,
        verbose: int = 1,
    ):
        validation_data = None
        fit_callbacks = []
        if X_validation is not None:
            validation_data = (X_validation, y_validation)
            fit_callbacks.append(callbacks.EarlyStopping(
                monitor="val_loss",
                patience=patience,
                restore_best_weights=True,
                verbose=verbose,
            ))
        return self.model.fit(
            X_train,
            y_train,
            validation_data=validation_data,
            epochs=epochs,
            batch_size=batch_size,
            callbacks=fit_callbacks,
            verbose=verbose,
        )

    def predict_probabilities(self, inputs, batch_size: int = 1024):
        return self.model.predict(inputs, batch_size=batch_size, verbose=0)

    def save(self, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self.model.save(path)

    @classmethod
    def load(cls, path: str):
        instance = cls.__new__(cls)
        instance.model = models.load_model(path)
        return instance
