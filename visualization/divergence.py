import anthropic
import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from config.settings import CLAUDE_MODEL, CLAUDE_MAX_TOKENS_DIVERGENCE

matplotlib.rcParams["figure.dpi"] = 120
matplotlib.rcParams["font.size"] = 11

client = anthropic.Anthropic()


def plot_nba_divergence(matches: list[dict], figsize=(12, 6)):
    """
    Scatter plot: sportsbook vs Polymarket home-win probabilities.
    Points far from the diagonal indicate potential value.
    """
    fig, ax = plt.subplots(figsize=figsize)

    sb_probs = [m["sb_home"] for m in matches]
    poly_probs = [m["poly_home"] for m in matches]

    ax.scatter(sb_probs, poly_probs, alpha=0.6,
               color="#e67e22", edgecolors="white", s=80)

    ax.plot([0, 1], [0, 1], "k--", alpha=0.3, linewidth=1)

    ax.fill_between([0, 1], [0.03, 1.03], [0, 1],
                    alpha=0.05, color="blue", label="Polymarket above")
    ax.fill_between([0, 1], [0, 1], [-0.03, 0.97],
                    alpha=0.05, color="red", label="Sportsbook above")

    ax.set_xlabel("Sportsbook P(Home Win)", fontsize=12)
    ax.set_ylabel("Polymarket P(Home Win)", fontsize=12)
    ax.set_title(
        "NBA: Sportsbook vs Polymarket\n"
        "Points far from diagonal → potential value",
        fontsize=14,
    )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.legend(fontsize=10)

    plt.tight_layout()
    plt.savefig("nba_divergence.png", bbox_inches="tight")
    plt.show()


def plot_triple_layer_bar(
    match_name: str,
    sportsbook: dict,
    polymarket: dict,
    ml_model: dict,
):
    """Grouped bar chart: three probability sources side by side."""
    fig, ax = plt.subplots(figsize=(10, 6))

    x = np.arange(2)
    width = 0.25
    labels = ["Home Win", "Away Win"]
    keys = ["home", "away"]

    bars1 = ax.bar(x - width, [sportsbook[k] for k in keys],
                   width, label="Sportsbook", color="#3498db")
    bars2 = ax.bar(x, [polymarket[k] for k in keys],
                   width, label="Polymarket", color="#e74c3c")
    bars3 = ax.bar(x + width, [ml_model[k] for k in keys],
                   width, label="ML Model", color="#2ecc71")

    ax.set_ylabel("Probability")
    ax.set_title(f"Triple Layer: {match_name}", fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend()

    for bars in [bars1, bars2, bars3]:
        for bar in bars:
            height = bar.get_height()
            ax.annotate(
                f"{height:.0%}",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3), textcoords="offset points",
                ha="center", va="bottom", fontsize=9,
            )

    plt.tight_layout()
    plt.savefig("nba_triple_bar.png", bbox_inches="tight")
    plt.show()


def claude_analyze_nba_divergence(
    match: str,
    sportsbook: dict,
    polymarket: dict,
    ml_model: dict,
    poly_liquidity: float,
    poly_volume_24h: float,
) -> str:
    """Claude analyzes divergences between three sources in NBA context."""
    prompt = f"""You are a senior NBA analyst. You have three sources of
probabilities for games. Analyze divergences.

**Game:** {match}

| Source | Home Win | Away Win |
|---|---|---|
| Sportsbook | {sportsbook['home']:.1%} | {sportsbook['away']:.1%} |
| Polymarket | {polymarket['home']:.1%} | {polymarket['away']:.1%} |
| ML model | {ml_model['home']:.1%} | {ml_model['away']:.1%} |

**Metadata Polymarket:**
- Liquidity: ${poly_liquidity:,.0f}
- 24h volume: ${poly_volume_24h:,.0f}

**Task:**
1. Where are the main divergences and what could they mean?
   (injuries, load management, lineup changes, matchup advantages)
2. Which source should be trusted more and why?
3. Are there signs of insider activity?
   (NBA injury reports come out ~30 min before games)
4. Forecast with confidence level.

Be specific, 5-8 sentences."""

    message = client.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=CLAUDE_MAX_TOKENS_DIVERGENCE,
        messages=[{"role": "user", "content": prompt}],
    )
    return message.content[0].text
