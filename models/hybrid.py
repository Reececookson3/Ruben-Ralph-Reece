import json

import anthropic
import pandas as pd

from config.settings import CLAUDE_MODEL, CLAUDE_MAX_TOKENS_SYNTHESIS
from data.polymarket import PolymarketClient, PolymarketOdds
from features.triple_layer import TripleLayerFeatures


class NBAHybridPredictor:
    """
    NBA prediction hybrid system (Triple Layer):
      ML model (quantitative analysis)
    + Polymarket (crowd intelligence)
    + Claude (qualitative analysis + synthesis)

    NBA-specific: binary classification, spread prediction,
    injury reports as a critical factor.
    """

    def __init__(self, ml_model, scaler, feature_names: list[str]):
        self.ml_model = ml_model
        self.scaler = scaler
        self.feature_names = feature_names
        self.client = anthropic.Anthropic()
        self.poly_client = PolymarketClient()
        self.triple_layer = TripleLayerFeatures()

    def predict(
        self,
        match_features: pd.DataFrame,
        home_team: str,
        away_team: str,
        polymarket_odds: PolymarketOdds | None = None,
        sportsbook_probs: dict | None = None,
    ) -> dict:
        """Full pipeline with three layers."""
        X_scaled = self.scaler.transform(
            match_features[self.feature_names]
        )
        ml_proba = self.ml_model.predict_proba(X_scaled)[0]
        ml_result = {
            "away_win": float(ml_proba[0]),
            "home_win": float(ml_proba[1]),
        }

        poly_probs = None
        if polymarket_odds:
            poly_probs = {
                "home": polymarket_odds.home_win,
                "away": polymarket_odds.away_win,
            }

        sb_probs = sportsbook_probs or {
            "home": ml_result["home_win"],
            "away": ml_result["away_win"],
        }

        divergence = {}
        if poly_probs:
            divergence = self.triple_layer.compute_divergence_features(
                sportsbook_probs=sb_probs,
                polymarket_probs=poly_probs,
                ml_probs={
                    "home": ml_result["home_win"],
                    "away": ml_result["away_win"],
                },
            )

        claude_analysis = self._get_claude_synthesis(
            home_team, away_team,
            ml_result, sb_probs, poly_probs,
            divergence, polymarket_odds,
        )

        final = self._triple_combine(
            ml_result, sb_probs, poly_probs, claude_analysis,
            poly_liquidity=(
                polymarket_odds.liquidity if polymarket_odds else 0
            ),
        )

        return {
            "match": f"{home_team} vs {away_team}",
            "layers": {
                "ml_model": ml_result,
                "sportsbook": sb_probs,
                "polymarket": poly_probs,
            },
            "divergence_features": divergence,
            "claude_analysis": claude_analysis,
            "final_prediction": final,
        }

    def _get_claude_synthesis(
        self, home, away, ml_proba, sb_probs, poly_probs,
        divergence, poly_odds,
    ) -> dict:
        poly_section = ""
        if poly_probs:
            poly_section = (
                f"\nPolymarket (crowd intelligence):\n"
                f"- Win {home}: {poly_probs['home']:.1%}\n"
                f"- Win {away}: {poly_probs['away']:.1%}\n"
                f"- Liquidity: ${poly_odds.liquidity:,.0f}\n"
                f"- 24h volume: ${poly_odds.volume_24h:,.0f}\n\n"
                f"KL-divergence (SB vs Poly): {divergence.get('kl_div_sb_poly', 0):.4f}\n"
                f"Source consensus: {'Yes' if divergence.get('all_three_agree') else 'No'}"
            )

        prompt = f"""You are a senior NBA analyst. Synthesize three sources.

Game: {home} (home) vs {away} (away)

ML model:
- Win {home}: {ml_proba['home_win']:.1%}
- Win {away}: {ml_proba['away_win']:.1%}

Sportsbook:
- Win {home}: {sb_probs['home']:.1%}
- Win {away}: {sb_probs['away']:.1%}
{poly_section}

Return ONLY JSON:
{{
    "confidence": <"high"|"medium"|"low">,
    "adjusted_home_win": <float 0-1>,
    "adjusted_away_win": <float 0-1>,
    "polymarket_trust_level": <"high"|"medium"|"low">,
    "divergence_interpretation": "<what the divergence means>",
    "key_insight": "<main takeaway>",
    "expected_margin": <int, expected point difference>,
    "risk_factor": "<main risk>"
}}"""

        message = self.client.messages.create(
            model=CLAUDE_MODEL,
            max_tokens=CLAUDE_MAX_TOKENS_SYNTHESIS,
            messages=[{"role": "user", "content": prompt}],
        )

        text = message.content[0].text.strip()
        try:
            start = text.find("{")
            end = text.rfind("}") + 1
            return json.loads(text[start:end])
        except (json.JSONDecodeError, ValueError):
            return {"error": "Failed to parse"}

    def _triple_combine(
        self, ml_result, sb_probs, poly_probs,
        claude_result, poly_liquidity,
    ) -> dict:
        """Adaptive weight merging based on Polymarket liquidity."""
        if "error" in claude_result:
            return {
                "predicted_result": max(ml_result, key=ml_result.get),
                "probabilities": ml_result,
                "source": "ml_only",
            }

        if poly_probs and poly_liquidity > 10_000:
            weights = {"ml": 0.35, "poly": 0.35, "sb": 0.15, "claude": 0.15}
        elif poly_probs and poly_liquidity > 1_000:
            weights = {"ml": 0.40, "poly": 0.20, "sb": 0.20, "claude": 0.20}
        else:
            weights = {"ml": 0.50, "poly": 0.0, "sb": 0.25, "claude": 0.25}

        combined = {}
        for key in ["home_win", "away_win"]:
            ml_key = "home" if key == "home_win" else "away"
            claude_key = f"adjusted_{key}"

            ml_val = ml_result[key]
            sb_val = sb_probs.get(ml_key, ml_val)
            poly_val = poly_probs.get(ml_key, ml_val) if poly_probs else ml_val
            claude_val = claude_result.get(claude_key, ml_val)

            combined[key] = (
                weights["ml"] * ml_val
                + weights["poly"] * poly_val
                + weights["sb"] * sb_val
                + weights["claude"] * claude_val
            )

        total = sum(combined.values())
        combined = {k: v / total for k, v in combined.items()}

        return {
            "predicted_result": max(combined, key=combined.get),
            "probabilities": combined,
            "weights_used": weights,
            "confidence": claude_result.get("confidence", "unknown"),
            "expected_margin": claude_result.get("expected_margin", 0),
            "insight": claude_result.get("key_insight", ""),
            "risk": claude_result.get("risk_factor", ""),
            "source": "triple_hybrid",
        }
