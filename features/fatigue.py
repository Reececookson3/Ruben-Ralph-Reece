import pandas as pd


def compute_nba_fatigue_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fatigue features for NBA:
    - Back-to-back (second game over 2 days)
    - Days rest
    - Rest advantage differential
    """
    df = df.sort_values("GAME_DATE").copy()

    rest_days_home = []
    rest_days_away = []
    last_match: dict[str, pd.Timestamp] = {}

    for _, row in df.iterrows():
        home = row["HOME_TEAM"]
        away = row["AWAY_TEAM"]
        date = row["GAME_DATE"]

        for team, rest_list in [(home, rest_days_home), (away, rest_days_away)]:
            if team in last_match:
                delta = (date - last_match[team]).days
                rest_list.append(min(delta, 14))
            else:
                rest_list.append(3)

        last_match[home] = date
        last_match[away] = date

    df["home_rest_days"] = rest_days_home
    df["away_rest_days"] = rest_days_away
    df["rest_advantage"] = df["home_rest_days"] - df["away_rest_days"]

    df["home_b2b"] = (df["home_rest_days"] == 1).astype(int)
    df["away_b2b"] = (df["away_rest_days"] == 1).astype(int)

    df["home_fatigued"] = (df["home_rest_days"] <= 1).astype(int)
    df["away_fatigued"] = (df["away_rest_days"] <= 1).astype(int)

    df["b2b_advantage_home"] = df["away_b2b"] - df["home_b2b"]

    return df
