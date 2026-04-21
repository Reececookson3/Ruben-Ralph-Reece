import pandas as pd


def add_spread_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert sportsbook lines to implied probabilities.

    Spread → P(win): uses Φ(spread / 13.5), where 13.5 is the empirical
    standard deviation of NBA margin-of-victory.
    Moneyline → P(win): standard American odds conversion, then vig-normalised.
    """
    df = df.copy()

    if "SPREAD" in df.columns:
        from scipy.stats import norm
        df["spread_prob_home"] = norm.cdf(-df["SPREAD"] / 13.5)
        df["spread_prob_away"] = 1 - df["spread_prob_home"]

    if "ML_HOME" in df.columns and "ML_AWAY" in df.columns:
        def ml_to_prob(ml):
            if ml < 0:
                return abs(ml) / (abs(ml) + 100)
            return 100 / (ml + 100)

        df["ml_prob_home"] = df["ML_HOME"].apply(ml_to_prob)
        df["ml_prob_away"] = df["ML_AWAY"].apply(ml_to_prob)

        total = df["ml_prob_home"] + df["ml_prob_away"]
        df["norm_prob_home"] = df["ml_prob_home"] / total
        df["norm_prob_away"] = df["ml_prob_away"] / total

        df["odds_spread"] = df["norm_prob_home"] - df["norm_prob_away"]

    return df
