import numpy as np
import pandas as pd


class DataCleaner:
    """NBA data cleaning and standardization."""

    @staticmethod
    def clean(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()

        df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"], errors="coerce")
        df = df.dropna(subset=["GAME_DATE"])
        df = df.sort_values("GAME_DATE").reset_index(drop=True)

        numeric_cols = [
            c for c in df.columns
            if c.startswith(("HOME_", "AWAY_"))
            and c not in ["HOME_TEAM", "AWAY_TEAM",
                          "HOME_TEAM_ID", "AWAY_TEAM_ID"]
        ]
        for col in numeric_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        df = df.dropna(subset=["HOME_PTS", "AWAY_PTS"])

        for prefix in ["HOME", "AWAY"]:
            df[f"{prefix}_POSS"] = (
                df[f"{prefix}_FGA"]
                + 0.44 * df[f"{prefix}_FTA"]
                - df[f"{prefix}_OREB"]
                + df[f"{prefix}_TOV"]
            )

        df["PACE"] = (df["HOME_POSS"] + df["AWAY_POSS"]) / 2

        for prefix, opp in [("HOME", "AWAY"), ("AWAY", "HOME")]:
            poss = df[f"{prefix}_POSS"].replace(0, np.nan)
            df[f"{prefix}_ORTG"] = df[f"{prefix}_PTS"] / poss * 100
            df[f"{prefix}_DRTG"] = df[f"{opp}_PTS"] / poss * 100
            df[f"{prefix}_NET_RTG"] = (
                df[f"{prefix}_ORTG"] - df[f"{prefix}_DRTG"]
            )

        return df
