import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import confusion_matrix

matplotlib.rcParams["figure.dpi"] = 120
matplotlib.rcParams["font.size"] = 11
sns.set_style("whitegrid")


def plot_model_comparison(results: dict):
    """Horizontal bar chart comparing model accuracy and log loss."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    names = list(results.keys())
    accs = [results[n]["accuracy_mean"] for n in names]
    acc_stds = [results[n]["accuracy_std"] for n in names]
    lls = [results[n]["log_loss_mean"] for n in names]
    ll_stds = [results[n]["log_loss_std"] for n in names]

    colors = ["#2ecc71", "#3498db", "#e74c3c", "#f39c12"]

    bars = axes[0].barh(names, accs, xerr=acc_stds,
                        color=colors, edgecolor="white", linewidth=1.5)
    axes[0].set_xlabel("Accuracy")
    axes[0].set_title("Model Accuracy (NBA, TimeSeriesSplit CV)")
    axes[0].set_xlim(0.5, 0.75)
    for bar, val in zip(bars, accs):
        axes[0].text(val + 0.005, bar.get_y() + bar.get_height() / 2,
                     f"{val:.3f}", va="center", fontweight="bold")

    bars = axes[1].barh(names, lls, xerr=ll_stds,
                        color=colors, edgecolor="white", linewidth=1.5)
    axes[1].set_xlabel("Log Loss")
    axes[1].set_title("Log Loss (lower = better)")
    for bar, val in zip(bars, lls):
        axes[1].text(val + 0.005, bar.get_y() + bar.get_height() / 2,
                     f"{val:.3f}", va="center", fontweight="bold")

    plt.tight_layout()
    plt.savefig("nba_model_comparison.png", bbox_inches="tight")
    plt.show()


def plot_nba_confusion_matrix(y_true, y_pred):
    """Confusion matrix for binary NBA classification."""
    cm = confusion_matrix(y_true, y_pred)
    labels = ["Away Win", "Home Win"]

    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Oranges",
        xticklabels=labels, yticklabels=labels,
        ax=ax, linewidths=0.5, linecolor="white",
        annot_kws={"size": 16, "weight": "bold"},
    )
    ax.set_xlabel("Predicted result", fontsize=12)
    ax.set_ylabel("Actual result", fontsize=12)
    ax.set_title("Confusion Matrix — NBA Ensemble", fontsize=14)

    cm_pct = cm / cm.sum(axis=1, keepdims=True)
    for i in range(2):
        for j in range(2):
            ax.text(j + 0.5, i + 0.75,
                    f"({cm_pct[i, j]:.0%})",
                    ha="center", va="center",
                    fontsize=10, color="gray")

    plt.tight_layout()
    plt.savefig("nba_confusion_matrix.png", bbox_inches="tight")
    plt.show()


def plot_feature_importance(model, feature_names: list[str], top_n: int = 15):
    """Horizontal bar chart of the top-N most important features."""
    if not hasattr(model, "feature_importances_"):
        return

    importances = model.feature_importances_
    indices = np.argsort(importances)[-top_n:]

    fig, ax = plt.subplots(figsize=(10, 8))
    colors = plt.cm.YlOrRd(np.linspace(0.3, 0.9, top_n))
    ax.barh(range(top_n), importances[indices],
            color=colors, edgecolor="white", linewidth=0.8)
    ax.set_yticks(range(top_n))
    ax.set_yticklabels([feature_names[i] for i in indices])
    ax.set_xlabel("Feature Importance")
    ax.set_title(f"NBA: Top-{top_n} Important Features", fontsize=14)

    plt.tight_layout()
    plt.savefig("nba_feature_importance.png", bbox_inches="tight")
    plt.show()
