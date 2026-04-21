import numpy as np
import pandas as pd


class NBAELO:
    """
    ELO ratings for NBA teams.

    K=20: 82-game season provides enough data; slower adaptation reduces noise.
    Home advantage = 100 ELO points (~3.5 points on the court).
    Margin of victory multiplier uses FiveThirtyEight formula.
    Regression to mean between seasons: ~25% (factor=0.75).
    """

    def __init__(self, k: int = 20, home_advantage: int = 100):
        self.k = k
        self.home_advantage = home_advantage
        self.ratings: dict[str, float] = {}

    def get_rating(self, team: str) -> float:
        return self.ratings.setdefault(team, 1500.0)

    def expected_score(self, rating_a: float, rating_b: float) -> float:
        return 1.0 / (1.0 + 10 ** ((rating_b - rating_a) / 400.0))

    def margin_multiplier(self, point_diff: int, elo_diff: float) -> float:
        """FiveThirtyEight MOV multiplier: ((|MOV| + 3)^0.8) / (7.5 + 0.006 * elo_diff)"""
        mov = abs(point_diff)
        return ((mov + 3) ** 0.8) / (7.5 + 0.006 * abs(elo_diff))

    def update(
        self, home: str, away: str, home_pts: int, away_pts: int
    ) -> tuple[float, float]:
        """Update ratings after a game."""
        r_home = self.get_rating(home) + self.home_advantage
        r_away = self.get_rating(away)

        e_home = self.expected_score(r_home, r_away)
        s_home = 1.0 if home_pts > away_pts else 0.0

        elo_diff = r_home - r_away
        m = self.margin_multiplier(home_pts - away_pts, elo_diff)

        self.ratings[home] += self.k * m * (s_home - e_home)
        self.ratings[away] += self.k * m * ((1 - s_home) - (1 - e_home))

        return self.ratings[home], self.ratings[away]

    def season_reset(self, regression_factor: float = 0.75):
        """Regression to mean between seasons."""
        mean_elo = np.mean(list(self.ratings.values()))
        for team in self.ratings:
            self.ratings[team] = (
                regression_factor * self.ratings[team]
                + (1 - regression_factor) * mean_elo
            )

    def compute_elo_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Iterate through all games chronologically, updating ELO after each one.
        Pre-match ratings are saved before the update so there's no data leakage.
        """
        df = df.sort_values("GAME_DATE").copy()
        elo_features = []
        current_season = None

        for _, row in df.iterrows():
            season = row.get("Season", "")
            if current_season and season != current_season:
                self.season_reset()
            current_season = season

            home = row["HOME_TEAM"]
            away = row["AWAY_TEAM"]

            r_home = self.get_rating(home)
            r_away = self.get_rating(away)

            e_home = self.expected_score(
                r_home + self.home_advantage, r_away
            )

            elo_features.append({
                "elo_home": r_home,
                "elo_away": r_away,
                "elo_diff": r_home - r_away,
                "elo_expected_home": e_home,
                "elo_expected_away": 1 - e_home,
            })

            if pd.notna(row.get("HOME_PTS")) and pd.notna(row.get("AWAY_PTS")):
                self.update(
                    home, away,
                    int(row["HOME_PTS"]),
                    int(row["AWAY_PTS"]),
                )

        return pd.concat(
            [df.reset_index(drop=True), pd.DataFrame(elo_features)],
            axis=1,
        )
