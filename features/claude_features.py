import json

import anthropic

from config.settings import CLAUDE_MODEL, CLAUDE_MAX_TOKENS_ANALYSIS

client = anthropic.Anthropic()


def claude_analyze_nba_matchup(
    home_team: str,
    away_team: str,
    home_form: dict,
    away_form: dict,
) -> dict:
    """
    Claude evaluates contextual factors of an NBA game that are hard to
    extract from numerical data alone.
    """
    prompt = f"""You are an expert NBA analyst. Analyze the upcoming game
and return ONLY JSON (no markdown, no comments) with the following scores
on a scale from 0.0 to 1.0:

Game: {home_team} (home) vs {away_team} (away)

{home_team} stats over last 10 games:
- Avg points: {home_form.get('avg_PTS', 'N/A'):.1f}
- Avg points allowed: {home_form.get('avg_OPP_PTS', 'N/A'):.1f}
- Net Rating: {home_form.get('avg_NET_RTG', 'N/A'):.1f}
- FG%: {home_form.get('avg_FG_PCT', 'N/A'):.1%}
- 3PT%: {home_form.get('avg_FG3_PCT', 'N/A'):.1%}
- Form (Win%): {home_form.get('Form', 'N/A'):.1%}
- Streak: {home_form.get('Streak', 'N/A')}

{away_team} stats over last 10 games:
- Avg points: {away_form.get('avg_PTS', 'N/A'):.1f}
- Avg points allowed: {away_form.get('avg_OPP_PTS', 'N/A'):.1f}
- Net Rating: {away_form.get('avg_NET_RTG', 'N/A'):.1f}
- FG%: {away_form.get('avg_FG_PCT', 'N/A'):.1%}
- 3PT%: {away_form.get('avg_FG3_PCT', 'N/A'):.1%}
- Form (Win%): {away_form.get('Form', 'N/A'):.1%}
- Streak: {away_form.get('Streak', 'N/A')}

Return JSON strictly in this format:
{{
    "home_offense_strength": <float>,
    "home_defense_strength": <float>,
    "away_offense_strength": <float>,
    "away_defense_strength": <float>,
    "home_momentum": <float>,
    "away_momentum": <float>,
    "pace_mismatch": <float>,
    "upset_probability": <float>,
    "home_win_confidence": <float>,
    "blowout_likelihood": <float>,
    "reasoning": "<brief explanation in 1-2 sentences>"
}}"""

    message = client.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=CLAUDE_MAX_TOKENS_ANALYSIS,
        messages=[{"role": "user", "content": prompt}],
    )

    response_text = message.content[0].text.strip()
    try:
        return json.loads(response_text)
    except json.JSONDecodeError:
        start = response_text.find("{")
        end = response_text.rfind("}") + 1
        if start != -1 and end > start:
            return json.loads(response_text[start:end])
        return {}
