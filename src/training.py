"""Participant folds and training with participant-held-out early stopping."""

import warnings
from contextlib import contextmanager
from copy import deepcopy
from time import perf_counter

import numpy as np
from sklearn.metrics import log_loss
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils import extmath


def group_folds(subjects, seed):
    """Rotate whole participant groups through test and validation once each."""
    people = sorted(set(subjects))
    if len(people) < 5:
        raise ValueError("Five-fold validation requires at least five participants.")
    shuffled = np.random.default_rng(seed).permutation(people)
    groups = [sorted(chunk.tolist()) for chunk in np.array_split(shuffled, 5)]
    folds = []
    for i, test in enumerate(groups):
        validation = groups[(i + 1) % len(groups)]
        train = sorted(set(people).difference(test, validation))
        folds.append({"train": train, "validation": validation, "test": test})
    return folds


@contextmanager
def _report_matmul_warnings_once():
    """Keep the first of each matmul warning from sklearn's dense BLAS call."""
    seen = set()
    with warnings.catch_warnings():
        previous = warnings.showwarning

        def show(message, category, filename, lineno, file=None, line=None):
            detail = str(message)
            if (category is RuntimeWarning and filename == extmath.__file__
                    and detail in {"divide by zero encountered in matmul",
                                   "overflow encountered in matmul",
                                   "invalid value encountered in matmul"}):
                if detail in seen:
                    return
                seen.add(detail)
            previous(message, category, filename, lineno, file=file, line=line)

        warnings.showwarning = show
        yield


def fit_with_validation(X_train, y_train, X_val, y_val, validation_subjects, seed, *,
                        max_epochs=200, patience=15, min_delta=0.001,
                        batch_size=200, learning_rate=0.001):
    """Return the best fitted pipeline, the epoch history, and its 1-based best epoch."""
    if max_epochs < 1 or patience < 1 or batch_size < 1:
        raise ValueError("Epoch limit, patience and batch size must be positive.")
    if not np.isfinite(min_delta) or min_delta < 0:
        raise ValueError("Minimum validation improvement must be finite and nonnegative.")
    if not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("Learning rate must be finite and positive.")
    if len(validation_subjects) != len(y_val) or not len(y_val):
        raise ValueError("Each validation window requires a participant and a label.")

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    # Inverse counts give each participant equal total weight in mean log loss.
    _, indices, counts = np.unique(validation_subjects, return_inverse=True, return_counts=True)
    validation_weights = 1.0 / counts[indices]
    model = MLPClassifier(
        hidden_layer_sizes=(12,), activation="tanh", solver="adam", alpha=0.0001,
        batch_size=min(batch_size, len(y_train)), learning_rate_init=learning_rate,
        shuffle=True, random_state=np.random.RandomState(seed), early_stopping=False,
    )
    history = []
    best_loss = np.inf
    patience_reference = np.inf
    stale_epochs = 0
    with _report_matmul_warnings_once():
        for epoch in range(1, max_epochs + 1):
            started = perf_counter()
            model.partial_fit(X_train, y_train, classes=[0, 1])
            probability = model.predict_proba(X_val)[:, 1]
            if (not np.isfinite(model.loss_) or not np.isfinite(probability).all()
                    or not all(np.isfinite(w).all() for w in model.coefs_ + model.intercepts_)):
                raise ValueError(f"Non-finite MLP weights, loss or validation probability at epoch {epoch}.")
            loss = float(log_loss(y_val, probability, labels=[0, 1], sample_weight=validation_weights))
            if not np.isfinite(loss):
                raise ValueError(f"Non-finite validation loss at epoch {epoch}.")

            if loss < best_loss:
                best_loss = loss
                best_epoch = epoch
                best_model = deepcopy(model)
            # Small reductions can accumulate before they count as a patience reset.
            if loss < patience_reference and patience_reference - loss >= min_delta:
                patience_reference = loss
                stale_epochs = 0
            else:
                stale_epochs += 1

            elapsed = perf_counter() - started
            history.append({"epoch": epoch, "train_loss": float(model.loss_),
                            "validation_log_loss": loss, "elapsed_seconds": elapsed})
            if epoch == 1 or epoch % 10 == 0 or epoch == max_epochs or stale_epochs == patience:
                print(f"  Epoch {epoch:3d}  train loss {model.loss_:.5f}  "
                      f"validation log loss {loss:.5f}  {elapsed:.3f}s", flush=True)
            if stale_epochs == patience:
                break

    return make_pipeline(scaler, best_model), history, best_epoch
