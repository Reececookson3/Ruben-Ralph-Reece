import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, log_loss
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier


def prepare_model_data(df: pd.DataFrame) -> tuple:
    """Prepare features and target for binary NBA classification (Win/Loss)."""
    feature_cols = [
        c for c in df.columns
        if c.startswith(("home_", "away_", "diff_",
                         "elo_", "h2h_", "rest_",
                         "b2b_", "norm_prob_", "odds_spread"))
        and "TEAM" not in c
    ]

    X = df[feature_cols].copy()
    y = df["HOME_WIN"].copy()

    X = X.fillna(X.median())

    print(f"Features: {X.shape[1]}")
    print(f"Games: {X.shape[0]}")
    print(f"Balance: Home Win={y.mean():.1%}, Away Win={1-y.mean():.1%}")

    return X, y, feature_cols


def train_and_evaluate(X: pd.DataFrame, y: pd.Series) -> tuple[dict, dict]:
    """
    Train models with TimeSeriesSplit.
    Target accuracy for NBA binary classification: ~65-72%.
    """
    tscv = TimeSeriesSplit(n_splits=5)
    scaler = StandardScaler()

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, C=0.5),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=8,
            min_samples_leaf=10, random_state=42,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=300, max_depth=5,
            learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, random_state=42,
            eval_metric="logloss",
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=200, max_depth=4,
            learning_rate=0.08, random_state=42,
        ),
    }

    results = {}

    for name, model in models.items():
        fold_accs = []
        fold_lls = []

        for train_idx, test_idx in tscv.split(X):
            X_train = scaler.fit_transform(X.iloc[train_idx])
            X_test = scaler.transform(X.iloc[test_idx])
            y_train = y.iloc[train_idx]
            y_test = y.iloc[test_idx]

            model.fit(X_train, y_train)
            preds = model.predict(X_test)
            proba = model.predict_proba(X_test)

            fold_accs.append(accuracy_score(y_test, preds))
            fold_lls.append(log_loss(y_test, proba))

        results[name] = {
            "accuracy_mean": np.mean(fold_accs),
            "accuracy_std": np.std(fold_accs),
            "log_loss_mean": np.mean(fold_lls),
            "log_loss_std": np.std(fold_lls),
        }

        print(f"\n{'='*50}")
        print(f"  {name}")
        print(f"  Accuracy:  {results[name]['accuracy_mean']:.4f} "
              f"± {results[name]['accuracy_std']:.4f}")
        print(f"  Log Loss:  {results[name]['log_loss_mean']:.4f} "
              f"± {results[name]['log_loss_std']:.4f}")

    return results, models
