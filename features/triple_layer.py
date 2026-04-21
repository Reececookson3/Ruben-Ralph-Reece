import numpy as np


class TripleLayerFeatures:
    """
    Combines three probability layers for NBA:
    1. Sportsbook (DraftKings/FanDuel) — moneyline/spread
    2. Polymarket — crowd intelligence
    3. ML model — quantitative model score

    NBA markets are binary (Win/Lose), so we work with two outcomes.
    """

    @staticmethod
    def compute_divergence_features(
        sportsbook_probs: dict,
        polymarket_probs: dict,
        ml_probs: dict | None = None,
    ) -> dict:
        features = {}

        for prefix, probs in [("sb", sportsbook_probs),
                               ("poly", polymarket_probs)]:
            features[f"{prefix}_prob_home"] = probs.get("home", 0)
            features[f"{prefix}_prob_away"] = probs.get("away", 0)

        epsilon = 1e-6
        kl_div = 0
        for key in ["home", "away"]:
            p = max(sportsbook_probs.get(key, epsilon), epsilon)
            q = max(polymarket_probs.get(key, epsilon), epsilon)
            kl_div += p * np.log(p / q)
        features["kl_div_sb_poly"] = kl_div

        for key in ["home", "away"]:
            sb = sportsbook_probs.get(key, 0)
            poly = polymarket_probs.get(key, 0)
            features[f"divergence_{key}"] = sb - poly
            features[f"abs_divergence_{key}"] = abs(sb - poly)

        features["max_divergence"] = max(
            features["abs_divergence_home"],
            features["abs_divergence_away"],
        )

        sb_fav = max(sportsbook_probs, key=sportsbook_probs.get)
        poly_fav = max(polymarket_probs, key=polymarket_probs.get)
        features["sources_agree"] = int(sb_fav == poly_fav)

        for key in ["home", "away"]:
            features[f"blended_prob_{key}"] = (
                0.5 * sportsbook_probs.get(key, 0)
                + 0.5 * polymarket_probs.get(key, 0)
            )

        if ml_probs:
            for key in ["home", "away"]:
                ml = ml_probs.get(key, 0)
                sb = sportsbook_probs.get(key, 0)
                poly = polymarket_probs.get(key, 0)

                features[f"ml_prob_{key}"] = ml
                features[f"ml_vs_sb_{key}"] = ml - sb
                features[f"ml_vs_poly_{key}"] = ml - poly
                features[f"triple_blend_{key}"] = (
                    0.40 * ml + 0.35 * poly + 0.25 * sb
                )

            ml_fav = max(ml_probs, key=ml_probs.get)
            features["all_three_agree"] = int(
                sb_fav == poly_fav == ml_fav
            )

        return features
