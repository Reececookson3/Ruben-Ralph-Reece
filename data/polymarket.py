import json
import time
from dataclasses import dataclass

import pandas as pd
import requests

from config.settings import GAMMA_API, CLOB_API


@dataclass
class PolymarketOdds:
    """Structure for storing Polymarket probabilities."""
    home_win: float
    away_win: float
    liquidity: float
    volume_24h: float
    market_slug: str
    last_updated: str


class PolymarketClient:
    """
    Client for fetching NBA markets from Polymarket.
    Gamma API — public REST API, no auth required.
    """

    HEADERS = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 Chrome/118.0.0.0 Safari/537.36"
        )
    }

    NBA_KEYWORDS = [
        "nba", "basketball", "lakers", "celtics", "warriors",
        "bucks", "nuggets", "76ers", "knicks", "heat",
        "cavaliers", "thunder", "timberwolves", "mavericks",
        "suns", "nets", "clippers", "hawks", "bulls",
        "nba finals", "nba playoffs", "nba champion",
    ]

    def search_nba_markets(self, limit: int = 200) -> list[dict]:
        """Search for NBA markets on Polymarket."""
        all_markets = []
        offset = 0

        while offset < limit:
            try:
                resp = requests.get(
                    f"{GAMMA_API}/markets",
                    params={
                        "active": "true",
                        "closed": "false",
                        "limit": 50,
                        "offset": offset,
                    },
                    headers=self.HEADERS,
                    timeout=15,
                )
                resp.raise_for_status()
                markets = resp.json()

                if not markets:
                    break

                for market in markets:
                    question = market.get("question", "").lower()
                    description = market.get("description", "").lower()
                    text = question + " " + description

                    if any(kw in text for kw in self.NBA_KEYWORDS):
                        all_markets.append(market)

                offset += 50
                time.sleep(0.5)

            except requests.RequestException as e:
                print(f"  ⚠ Request error: {e}")
                break

        print(f"  ✓ Found {len(all_markets)} NBA markets")
        return all_markets

    def extract_match_odds(self, market: dict) -> PolymarketOdds | None:
        """
        Extract probability from market data.
        NBA markets are binary (Win/Lose, no draw).
        """
        try:
            prices_raw = market.get("outcomePrices", "[]")

            if isinstance(prices_raw, str):
                prices = json.loads(prices_raw)
            else:
                prices = prices_raw

            if len(prices) < 2:
                return None

            prices = [float(p) for p in prices]

            return PolymarketOdds(
                home_win=prices[0],
                away_win=prices[1],
                liquidity=float(market.get("liquidity", 0) or 0),
                volume_24h=float(market.get("volume24hr", 0) or 0),
                market_slug=market.get("slug", ""),
                last_updated=market.get("updatedAt", ""),
            )

        except (ValueError, IndexError, KeyError) as e:
            print(f"  ⚠ Could not extract prices: {e}")
            return None


class PolymarketHistorical:
    """Retrieve historical prices for backtesting."""

    def get_price_history(
        self, token_id: str, interval: str = "1d",
        fidelity: int = 60,
    ) -> pd.DataFrame:
        try:
            resp = requests.get(
                f"{CLOB_API}/prices-history",
                params={
                    "market": token_id,
                    "interval": interval,
                    "fidelity": fidelity,
                },
                timeout=15,
            )
            resp.raise_for_status()
            data = resp.json()

            if not data or "history" not in data:
                return pd.DataFrame()

            df = pd.DataFrame(data["history"])
            df["timestamp"] = pd.to_datetime(df["t"], unit="s")
            df["price"] = df["p"].astype(float)
            return df[["timestamp", "price"]].sort_values("timestamp")

        except requests.RequestException as e:
            print(f"  ⚠ Error: {e}")
            return pd.DataFrame()

    def get_orderbook_snapshot(self, token_id: str) -> dict:
        """
        Snapshot order book — liquidity depth.
        NBA markets usually have high liquidity → more reliable signal.
        """
        try:
            resp = requests.get(
                f"{CLOB_API}/book",
                params={"token_id": token_id},
                timeout=15,
            )
            resp.raise_for_status()
            book = resp.json()

            bids = book.get("bids", [])
            asks = book.get("asks", [])

            total_bid = sum(float(b.get("size", 0)) for b in bids)
            total_ask = sum(float(a.get("size", 0)) for a in asks)

            best_bid = float(bids[0]["price"]) if bids else 0
            best_ask = float(asks[0]["price"]) if asks else 1
            spread = best_ask - best_bid
            midpoint = (best_bid + best_ask) / 2

            return {
                "midpoint": midpoint,
                "spread": spread,
                "spread_pct": spread / midpoint if midpoint > 0 else 0,
                "bid_depth_usd": total_bid,
                "ask_depth_usd": total_ask,
                "total_depth": total_bid + total_ask,
                "imbalance": (
                    (total_bid - total_ask) / (total_bid + total_ask)
                    if (total_bid + total_ask) > 0 else 0
                ),
            }

        except (requests.RequestException, IndexError, ValueError):
            return {}
