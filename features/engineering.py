import numpy as np
import pandas as pd


class NBAFeatureEngineer:
    """
    Feature generation based on historical team statistics.
    Uses only data available BEFORE each game starts.
    """

    def __init__(self, window: int = 10):
        self.window = window

    def compute_team_stats(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute rolling averages for each team over the last N games.
        window=10 balances recency and sample size across an 82-game season.
        """
        df = df.sort_values("GAME_DATE").copy()

        stat_cols = [
            "PTS", "FG_PCT", "FG3_PCT", "FT_PCT",
            "OREB", "DREB", "REB", "AST", "STL",
            "BLK", "TOV", "PF", "POSS", "ORTG", "DRTG",
            "NET_RTG",
        ]

        home_records = []
        away_records = []

        for _, row in df.iterrows():
            home_row = {
                "Date": row["GAME_DATE"],
                "Team": row["HOME_TEAM"],
                "IsHome": 1,
                "Win": row["HOME_WIN"],
                "PointDiff": row["HOME_PTS"] - row["AWAY_PTS"],
            }
            away_row = {
                "Date": row["GAME_DATE"],
                "Team": row["AWAY_TEAM"],
                "IsHome": 0,
                "Win": 1 - row["HOME_WIN"],
                "PointDiff": row["AWAY_PTS"] - row["HOME_PTS"],
            }

            for col in stat_cols:
                home_row[col] = row.get(f"HOME_{col}", np.nan)
                away_row[col] = row.get(f"AWAY_{col}", np.nan)
                home_row[f"OPP_{col}"] = row.get(f"AWAY_{col}", np.nan)
                away_row[f"OPP_{col}"] = row.get(f"HOME_{col}", np.nan)

            home_records.append(home_row)
            away_records.append(away_row)

        all_records = pd.DataFrame(home_records + away_records)
        all_records = all_records.sort_values("Date")

        rolling_cols = stat_cols + [f"OPP_{c}" for c in stat_cols]
        rolling_cols += ["Win", "PointDiff"]

        rolling_stats = {}
        for team in all_records["Team"].unique():
            team_data = all_records[all_records["Team"] == team].copy()

            for col in rolling_cols:
                team_data[f"avg_{col}"] = (
                    team_data[col]
                    .shift(1)
                    .rolling(window=self.window, min_periods=5)
                    .mean()
                )

            team_data["Form"] = (
                team_data["Win"]
                .shift(1)
                .rolling(window=self.window, min_periods=5)
                .mean()
            )

            team_data["Streak"] = self._compute_streak(
                team_data["Win"].shift(1)
            )

            rolling_stats[team] = team_data

        return pd.concat(rolling_stats.values())

    @staticmethod
    def _compute_streak(wins: pd.Series) -> pd.Series:
        """Compute current winning (+) / losing (-) streak."""
        streak = []
        current = 0
        for w in wins:
            if pd.isna(w):
                streak.append(0)
                continue
            if w == 1:
                current = max(1, current + 1)
            else:
                current = min(-1, current - 1)
            streak.append(current)
        return pd.Series(streak, index=wins.index)

    def build_match_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Join home and away team statistics for each game."""
        team_stats = self.compute_team_stats(df)

        stat_features = [
            c for c in team_stats.columns if c.startswith("avg_")
        ]
        stat_features += ["Form", "Streak"]

        features_list = []

        for idx, match in df.iterrows():
            home = match["HOME_TEAM"]
            away = match["AWAY_TEAM"]
            date = match["GAME_DATE"]

            home_stats = team_stats[
                (team_stats["Team"] == home)
                & (team_stats["Date"] == date)
                & (team_stats["IsHome"] == 1)
            ]
            away_stats = team_stats[
                (team_stats["Team"] == away)
                & (team_stats["Date"] == date)
                & (team_stats["IsHome"] == 0)
            ]

            if home_stats.empty or away_stats.empty:
                continue

            row = {"match_idx": idx}
            for feat in stat_features:
                h_val = home_stats[feat].values[0]
                a_val = away_stats[feat].values[0]
                row[f"home_{feat}"] = h_val
                row[f"away_{feat}"] = a_val
                row[f"diff_{feat}"] = h_val - a_val

            features_list.append(row)

        features_df = pd.DataFrame(features_list).set_index("match_idx")
        result = df.join(features_df, how="inner")
        return result.dropna(subset=list(features_df.columns))
