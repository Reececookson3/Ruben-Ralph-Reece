import numpy as np
import pandas as pd


def compute_four_factors(df: pd.DataFrame) -> pd.DataFrame:
    """
    Dean Oliver's Four Factors — key metrics of basketball team efficiency:

    1. eFG%  = (FGM + 0.5 * FG3M) / FGA
    2. TOV%  = TOV / (FGA + 0.44 * FTA + TOV)
    3. ORB%  = OREB / (OREB + OPP_DREB)
    4. FT Rate = FTM / FGA
    """
    df = df.copy()

    for prefix, opp_prefix in [("HOME", "AWAY"), ("AWAY", "HOME")]:
        df[f"{prefix}_eFG_PCT"] = (
            (df[f"{prefix}_FGM"] + 0.5 * df[f"{prefix}_FG3M"])
            / df[f"{prefix}_FGA"].replace(0, np.nan)
        )

        df[f"{prefix}_TOV_PCT"] = (
            df[f"{prefix}_TOV"]
            / (
                df[f"{prefix}_FGA"]
                + 0.44 * df[f"{prefix}_FTA"]
                + df[f"{prefix}_TOV"]
            ).replace(0, np.nan)
        )

        df[f"{prefix}_ORB_PCT"] = (
            df[f"{prefix}_OREB"]
            / (
                df[f"{prefix}_OREB"] + df[f"{opp_prefix}_DREB"]
            ).replace(0, np.nan)
        )

        df[f"{prefix}_FT_RATE"] = (
            df[f"{prefix}_FTM"]
            / df[f"{prefix}_FGA"].replace(0, np.nan)
        )

        df[f"{prefix}_TS_PCT"] = (
            df[f"{prefix}_PTS"]
            / (2 * (
                df[f"{prefix}_FGA"]
                + 0.44 * df[f"{prefix}_FTA"]
            )).replace(0, np.nan)
        )

        df[f"{prefix}_AST_RATIO"] = (
            df[f"{prefix}_AST"]
            / df[f"{prefix}_FGM"].replace(0, np.nan)
        )

    return df
