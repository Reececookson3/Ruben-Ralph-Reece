from copy import deepcopy

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler


class AblationStudy:
    """
    Ablation Study for NBA — measures contribution of each data layer:
      A) ML model only
      B) ML + sportsbook lines
      C) ML + sportsbook + Polymarket
      D) ML + sportsbook + Polymarket + Claude features
    """

    def __init__(self, base_model, scaler: StandardScaler, feature_sets: dict):
        self.base_model = base_model
        self.scaler = scaler
        self.feature_sets = feature_sets

    def run(self, df: pd.DataFrame, y: pd.Series) -> dict:
        tscv = TimeSeriesSplit(n_splits=5)
        results = {}

        for config_name, features in self.feature_sets.items():
            X = df[features].fillna(df[features].median())
            fold_acc, fold_ll = [], []

            for train_idx, test_idx in tscv.split(X):
                model = deepcopy(self.base_model)
                sc = deepcopy(self.scaler)

                X_tr = sc.fit_transform(X.iloc[train_idx])
                X_te = sc.transform(X.iloc[test_idx])

                model.fit(X_tr, y.iloc[train_idx])
                proba = model.predict_proba(X_te)
                preds = model.predict(X_te)

                fold_acc.append(accuracy_score(y.iloc[test_idx], preds))
                fold_ll.append(log_loss(y.iloc[test_idx], proba))

            results[config_name] = {
                "accuracy": np.mean(fold_acc),
                "accuracy_std": np.std(fold_acc),
                "log_loss": np.mean(fold_ll),
                "log_loss_std": np.std(fold_ll),
            }

        return results

    @staticmethod
    def print_results(results: dict):
        print(f"\n{'='*65}")
        print(f"  {'Config':<25s} {'Accuracy':>10s} {'Log Loss':>10s}")
        print(f"{'='*65}")
        baseline_acc = None
        for name, m in sorted(results.items()):
            acc, ll = m["accuracy"], m["log_loss"]
            if baseline_acc is None:
                baseline_acc = acc
                delta = ""
            else:
                diff = acc - baseline_acc
                delta = f"  ({'+' if diff > 0 else ''}{diff:.2%})"
            print(
                f"  {name:<25s} {acc:>8.4f}±{m['accuracy_std']:.3f}"
                f"  {ll:>8.4f}{delta}"
            )
        print(f"{'='*65}")
