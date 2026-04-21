import anthropic

from config.settings import (
    CLAUDE_MODEL,
    CLAUDE_MAX_TOKENS_REPORT,
    CLAUDE_MAX_TOKENS_SLATE,
)

client = anthropic.Anthropic()


def generate_nba_prediction_report(
    home_team: str,
    away_team: str,
    model_proba: dict,
    stats: dict,
) -> str:
    """Analytical report on an upcoming NBA game."""
    prompt = f"""You are a professional NBA analyst. Based on the data from
ML models and statistics, compose a brief analytical report.

## Data models

Game: **{home_team}** vs **{away_team}**

Probabilities (ML Ensemble):
- Win {home_team}: {model_proba['home_win']:.1%}
- Win {away_team}: {model_proba['away_win']:.1%}

Stats for {home_team} (last 10 games):
- Points (avg): {stats['home_avg_PTS']:.1f}
- Net Rating: {stats['home_avg_NET_RTG']:.1f}
- eFG%: {stats['home_eFG']:.1%}
- TOV%: {stats['home_TOV_PCT']:.1%}
- Form (Win%): {stats['home_Form']:.1%}
- Streak: {stats['home_Streak']}

Stats for {away_team} (last 10 games):
- Points (avg): {stats['away_avg_PTS']:.1f}
- Net Rating: {stats['away_avg_NET_RTG']:.1f}
- eFG%: {stats['away_eFG']:.1%}
- TOV%: {stats['away_TOV_PCT']:.1%}
- Form (Win%): {stats['away_Form']:.1%}
- Streak: {stats['away_Streak']}

## Task
1. Key prediction factors (Four Factors, matchup advantages)
2. Result forecast + expected margin
3. Confidence score (high / medium / low)
4. Potential upset scenarios

Concise and professional."""

    message = client.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=CLAUDE_MAX_TOKENS_REPORT,
        messages=[{"role": "user", "content": prompt}],
    )
    return message.content[0].text


def analyze_nba_slate(games: list[dict]) -> str:
    """
    Analyze all games of the day in a single Claude call.
    A typical NBA slate = 5-15 games.
    """
    games_text = ""
    for i, g in enumerate(games, 1):
        games_text += (
            f"\n{i}. {g['home']} vs {g['away']}\n"
            f"   ML: Home={g['prob_H']:.0%} | Away={g['prob_A']:.0%}\n"
            f"   ELO: {g['elo_home']:.0f} vs {g['elo_away']:.0f}\n"
            f"   B2B: Home={'Yes' if g.get('home_b2b') else 'No'} | "
            f"Away={'Yes' if g.get('away_b2b') else 'No'}\n"
        )

    prompt = f"""Analyze the NBA slate. For each game:
- Forecast (winner)
- Confidence (⭐ / ⭐⭐ / ⭐⭐⭐)
- Expected margin
- Brief comment (1 sentence)

Games:
{games_text}

At the end: top 3 best bets from the slate (highest confidence)."""

    message = client.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=CLAUDE_MAX_TOKENS_SLATE,
        messages=[{"role": "user", "content": prompt}],
    )
    return message.content[0].text
