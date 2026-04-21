import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, log_loss
from sklearn.preprocessing import StandardScaler


class WalkForwardBacktest:
    """
    Walk-forward backtester for NBA: train on past games, predict the next slate.
    step_size=15 approximates one NBA game day (5-15 games on average).
    """

    def __init__(
        self,
        model,
        scaler: StandardScaler,
        initial_train_size: int = 1000,
        step_size: int = 15,
    ):
        self.model = model
        self.scaler = scaler
        self.initial_train_size = initial_train_size
        self.step_size = step_size

    def run(self, X: pd.DataFrame, y: pd.Series) -> dict:
        all_preds = []
        all_proba = []
        all_true = []

        for start in range(
            self.initial_train_size,
            len(X) - self.step_size,
            self.step_size,
        ):
            end = start + self.step_size

            X_train = X.iloc[:start]
            y_train = y.iloc[:start]
            X_test = X.iloc[start:end]
            y_test = y.iloc[start:end]

            X_train_s = self.scaler.fit_transform(X_train)
            X_test_s = self.scaler.transform(X_test)

            self.model.fit(X_train_s, y_train)
            preds = self.model.predict(X_test_s)
            proba = self.model.predict_proba(X_test_s)

            all_preds.extend(preds)
            all_proba.extend(proba)
            all_true.extend(y_test.values)

        all_preds = np.array(all_preds)
        all_proba = np.array(all_proba)
        all_true = np.array(all_true)

        acc = accuracy_score(all_true, all_preds)
        ll = log_loss(all_true, all_proba)

        print(f"Walk-Forward NBA Backtest:")
        print(f"  Total predictions: {len(all_preds)}")
        print(f"  Accuracy: {acc:.4f}")
        print(f"  Log Loss: {ll:.4f}")
        print(f"\n{classification_report(all_true, all_preds, target_names=['Away Win', 'Home Win'])}")

        return {
            "predictions": all_preds,
            "probabilities": all_proba,
            "actuals": all_true,
            "accuracy": acc,
            "log_loss": ll,
        }
