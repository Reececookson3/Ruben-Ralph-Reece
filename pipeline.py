import schedule
import time
from datetime import datetime

import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from config.settings import NBA_SEASONS
from data.cleaner import DataCleaner
from data.loader import NBADataLoader
from evaluation.metrics import compute_h2h_features
from features.elo import NBAELO
from features.engineering import NBAFeatureEngineer
from features.fatigue import compute_nba_fatigue_features
from features.four_factors import compute_four_factors
from models.train import prepare_model_data


class NBAPredictionPipeline:
    """
    Automated daily pipeline:
    data loading → feature engineering → model update → today's predictions.

    NBA slate is typically 7:00–10:00 PM ET; running at 5:00 PM ET
    ensures predictions are ready before tip-off.
    """

    def __init__(self, seasons: list[str] = NBA_SEASONS):
        self.loader = NBADataLoader(seasons=seasons)
        self.engineer = NBAFeatureEngineer(window=10)
        self.model = XGBClassifier(
            n_estimators=300, max_depth=5,
            learning_rate=0.05, random_state=42,
            eval_metric="logloss",
        )
        self.scaler = StandardScaler()

    def run_daily(self) -> bool:
        print(f"\n{'='*60}")
        print(f"  NBA Pipeline: {datetime.now()}")
        print(f"{'='*60}\n")

        raw = self.loader.load_all()
        clean = DataCleaner.clean(raw)
        featured = self.engineer.build_match_features(clean)
        featured = compute_four_factors(featured)

        elo = NBAELO(k=20, home_advantage=100)
        featured = elo.compute_elo_features(featured)
        featured = compute_nba_fatigue_features(featured)
        featured = compute_h2h_features(featured)

        X, y, _ = prepare_model_data(featured)
        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled, y)

        acc = accuracy_score(y, self.model.predict(X_scaled))
        print(f"  Training accuracy: {acc:.4f}")
        print(f"  Pipeline completed.")
        return True


def run_scheduled(et_time: str = "17:00"):
    """Run the pipeline on a daily schedule at the given ET time."""
    pipeline = NBAPredictionPipeline()
    schedule.every().day.at(et_time).do(pipeline.run_daily)
    print(f"Scheduled daily run at {et_time} ET. Waiting...")
    while True:
        schedule.run_pending()
        time.sleep(60)


if __name__ == "__main__":
    pipeline = NBAPredictionPipeline()
    pipeline.run_daily()
