import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import confusion_matrix

import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns

matplotlib.rcParams["figure.dpi"] = 120
matplotlib.rcParams["font.size"] = 11
sns.set_style("whitegrid")


def plot_nba_calibration(y_true, y_proba):
    """Calibration plot for NBA binary classification (Home Win)."""
    prob_true, prob_pred = calibration_curve(
        y_true, y_proba[:, 1],
        n_bins=10, strategy="uniform",
    )

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.plot([0, 1], [0, 1], "k--", label="Perfectly calibrated")
    ax.plot(prob_pred, prob_true, "s-", color="#e67e22",
            label="NBA Model", linewidth=2, markersize=8)
    ax.fill_between(prob_pred, prob_true, prob_pred,
                    alpha=0.1, color="#e67e22")

    ax.set_xlabel("Predicted P(Home Win)")
    ax.set_ylabel("Actual home win fraction")
    ax.set_title("NBA Calibration Curve")
    ax.legend(loc="lower right")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    plt.tight_layout()
    plt.savefig("nba_calibration.png", bbox_inches="tight")
    plt.show()


def compute_h2h_features(df: pd.DataFrame, n_last: int = 5) -> pd.DataFrame:
    """
    Head-to-head statistics between teams.
    Some matchups have persistent patterns based on play-style advantages.
    """
    df = df.sort_values("GAME_DATE").copy()
    h2h_features = []

    for idx, row in df.iterrows():
        home = row["HOME_TEAM"]
        away = row["AWAY_TEAM"]
        date = row["GAME_DATE"]

        prev = df[
            (df["GAME_DATE"] < date)
            & (
                ((df["HOME_TEAM"] == home) & (df["AWAY_TEAM"] == away))
                | ((df["HOME_TEAM"] == away) & (df["AWAY_TEAM"] == home))
            )
        ].tail(n_last)

        if len(prev) < 2:
            h2h_features.append({
                "h2h_home_wins": np.nan,
                "h2h_avg_point_diff": np.nan,
                "h2h_avg_total_pts": np.nan,
            })
            continue

        home_wins = 0
        total_diff = 0
        total_pts = 0

        for _, p in prev.iterrows():
            game_total = p["HOME_PTS"] + p["AWAY_PTS"]
            total_pts += game_total

            if p["HOME_TEAM"] == home:
                if p["HOME_WIN"] == 1:
                    home_wins += 1
                total_diff += p["HOME_PTS"] - p["AWAY_PTS"]
            else:
                if p["HOME_WIN"] == 0:
                    home_wins += 1
                total_diff += p["AWAY_PTS"] - p["HOME_PTS"]

        n = len(prev)
        h2h_features.append({
            "h2h_home_wins": home_wins / n,
            "h2h_avg_point_diff": total_diff / n,
            "h2h_avg_total_pts": total_pts / n,
        })

    h2h_df = pd.DataFrame(h2h_features, index=df.index)
    return pd.concat([df, h2h_df], axis=1)
