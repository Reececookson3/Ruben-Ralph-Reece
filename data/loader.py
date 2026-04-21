import time

import pandas as pd
from nba_api.stats.endpoints import LeagueGameFinder
from nba_api.stats.static import teams


class NBADataLoader:
    """
    Historical NBA game data loader.
    Source: nba_api (wrapper over NBA.com API)
    """

    REQUEST_DELAY = 0.6

    def __init__(self, seasons: list[str]):
        """
        Args:
            seasons: list of seasons in format ["2025-26", "2024-25", ...]
        """
        self.seasons = seasons
        self.team_map = {
            t["id"]: t["abbreviation"]
            for t in teams.get_teams()
        }

    def load_season_games(self, season: str) -> pd.DataFrame:
        """
        Load all NBA regular season games.

        nba_api returns one row per team per game.
        We merge home and away rows into a single record.
        """
        try:
            finder = LeagueGameFinder(
                season_nullable=season,
                league_id_nullable="00",
                season_type_nullable="Regular Season",
            )
            time.sleep(self.REQUEST_DELAY)

            df = finder.get_data_frames()[0]

            if df.empty:
                print(f"  ⚠ No data for season {season}")
                return pd.DataFrame()

            df["IS_HOME"] = df["MATCHUP"].str.contains("vs.").astype(int)

            home = df[df["IS_HOME"] == 1].copy()
            away = df[df["IS_HOME"] == 0].copy()

            home_cols = {
                "TEAM_ID": "HOME_TEAM_ID",
                "TEAM_ABBREVIATION": "HOME_TEAM",
                "PTS": "HOME_PTS",
                "FGM": "HOME_FGM", "FGA": "HOME_FGA",
                "FG_PCT": "HOME_FG_PCT",
                "FG3M": "HOME_FG3M", "FG3A": "HOME_FG3A",
                "FG3_PCT": "HOME_FG3_PCT",
                "FTM": "HOME_FTM", "FTA": "HOME_FTA",
                "FT_PCT": "HOME_FT_PCT",
                "OREB": "HOME_OREB", "DREB": "HOME_DREB",
                "REB": "HOME_REB",
                "AST": "HOME_AST", "STL": "HOME_STL",
                "BLK": "HOME_BLK", "TOV": "HOME_TOV",
                "PF": "HOME_PF",
                "PLUS_MINUS": "HOME_PLUS_MINUS",
            }
            away_cols = {
                "TEAM_ID": "AWAY_TEAM_ID",
                "TEAM_ABBREVIATION": "AWAY_TEAM",
                "PTS": "AWAY_PTS",
                "FGM": "AWAY_FGM", "FGA": "AWAY_FGA",
                "FG_PCT": "AWAY_FG_PCT",
                "FG3M": "AWAY_FG3M", "FG3A": "AWAY_FG3A",
                "FG3_PCT": "AWAY_FG3_PCT",
                "FTM": "AWAY_FTM", "FTA": "AWAY_FTA",
                "FT_PCT": "AWAY_FT_PCT",
                "OREB": "AWAY_OREB", "DREB": "AWAY_DREB",
                "REB": "AWAY_REB",
                "AST": "AWAY_AST", "STL": "AWAY_STL",
                "BLK": "AWAY_BLK", "TOV": "AWAY_TOV",
                "PF": "AWAY_PF",
                "PLUS_MINUS": "AWAY_PLUS_MINUS",
            }

            home = home.rename(columns=home_cols)
            away = away.rename(columns=away_cols)

            merged = home.merge(
                away[list(away_cols.values()) + ["GAME_ID"]],
                on="GAME_ID",
                how="inner",
            )

            merged["HOME_WIN"] = (
                merged["HOME_PTS"] > merged["AWAY_PTS"]
            ).astype(int)

            merged["GAME_DATE"] = pd.to_datetime(merged["GAME_DATE"])
            merged["Season"] = season

            return merged

        except Exception as e:
            print(f"  ⚠ Loading error {season}: {e}")
            return pd.DataFrame()

    def load_all(self) -> pd.DataFrame:
        """Load all seasons."""
        frames = []
        for season in self.seasons:
            df = self.load_season_games(season)
            if not df.empty:
                frames.append(df)
                print(f"  ✓ Season {season}: {len(df)} games")

        result = pd.concat(frames, ignore_index=True)
        print(f"\nTotal loaded: {len(result)} games")
        return result
