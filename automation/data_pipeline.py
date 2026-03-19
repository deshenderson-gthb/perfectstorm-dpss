"""
Automated Data Pipeline for PerfectStorm DPSS
==============================================
Run this script via cron or scheduler for automated data updates and alerts.

Usage:
    python automation/data_pipeline.py --mode fetch
    python automation/data_pipeline.py --mode alerts
    python automation/data_pipeline.py --mode full

Cron example (every 15 minutes during market hours):
    */15 9-16 * * 1-5 cd /path/to/perfectstorm-dpss && python automation/data_pipeline.py --mode full
"""

import argparse
import json
import logging
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import yfinance as yf

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('automation/pipeline.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Configuration
CONFIG_FILE = Path('automation/config.json')
DATA_DIR = Path('automation/data')
ALERTS_FILE = Path('automation/alerts.json')

DEFAULT_CONFIG = {
    "watchlist": ["SPY", "QQQ", "AAPL", "MSFT", "GOOGL", "TSLA", "BTC-USD", "ETH-USD"],
    "alert_rules": {
        "rsi_oversold": 30,
        "rsi_overbought": 70,
        "price_change_threshold": 5.0,
        "volume_spike_multiplier": 2.0
    },
    "notifications": {
        "enabled": False,
        "webhook_url": "",
        "email": ""
    }
}


def load_config() -> dict:
    """Load configuration from file or create default."""
    if CONFIG_FILE.exists():
        with open(CONFIG_FILE, 'r') as f:
            return json.load(f)
    else:
        save_config(DEFAULT_CONFIG)
        return DEFAULT_CONFIG


def save_config(config: dict):
    """Save configuration to file."""
    CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(CONFIG_FILE, 'w') as f:
        json.dump(config, f, indent=2)


def fetch_data(ticker: str, period: str = "1mo") -> Optional[pd.DataFrame]:
    """Fetch market data for a single ticker."""
    try:
        stock = yf.Ticker(ticker)
        df = stock.history(period=period)
        if df.empty:
            logger.warning(f"No data returned for {ticker}")
            return None
        return df
    except Exception as e:
        logger.error(f"Error fetching {ticker}: {e}")
        return None


def calculate_rsi(prices: pd.Series, window: int = 14) -> float:
    """Calculate current RSI value."""
    delta = prices.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    return rsi.iloc[-1]


def calculate_macd(prices: pd.Series) -> tuple:
    """Calculate MACD values."""
    ema12 = prices.ewm(span=12, adjust=False).mean()
    ema26 = prices.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()
    return macd.iloc[-1], signal.iloc[-1]


def check_alerts(ticker: str, df: pd.DataFrame, config: dict) -> list:
    """Check for alert conditions."""
    alerts = []
    rules = config.get('alert_rules', {})

    if len(df) < 2:
        return alerts

    current_price = df['Close'].iloc[-1]
    prev_close = df['Close'].iloc[-2]
    price_change_pct = ((current_price - prev_close) / prev_close) * 100

    # RSI alerts
    rsi = calculate_rsi(df['Close'])
    if rsi < rules.get('rsi_oversold', 30):
        alerts.append({
            'ticker': ticker,
            'type': 'RSI_OVERSOLD',
            'message': f"{ticker} RSI is oversold at {rsi:.1f}",
            'value': rsi,
            'timestamp': datetime.now().isoformat()
        })
    elif rsi > rules.get('rsi_overbought', 70):
        alerts.append({
            'ticker': ticker,
            'type': 'RSI_OVERBOUGHT',
            'message': f"{ticker} RSI is overbought at {rsi:.1f}",
            'value': rsi,
            'timestamp': datetime.now().isoformat()
        })

    # Price change alerts
    threshold = rules.get('price_change_threshold', 5.0)
    if abs(price_change_pct) > threshold:
        direction = "up" if price_change_pct > 0 else "down"
        alerts.append({
            'ticker': ticker,
            'type': 'PRICE_SPIKE',
            'message': f"{ticker} moved {direction} {abs(price_change_pct):.1f}%",
            'value': price_change_pct,
            'timestamp': datetime.now().isoformat()
        })

    # Volume spike alerts
    avg_volume = df['Volume'].rolling(20).mean().iloc[-1]
    current_volume = df['Volume'].iloc[-1]
    volume_ratio = current_volume / avg_volume if avg_volume > 0 else 0

    if volume_ratio > rules.get('volume_spike_multiplier', 2.0):
        alerts.append({
            'ticker': ticker,
            'type': 'VOLUME_SPIKE',
            'message': f"{ticker} volume is {volume_ratio:.1f}x average",
            'value': volume_ratio,
            'timestamp': datetime.now().isoformat()
        })

    # MACD crossover
    macd, signal = calculate_macd(df['Close'])
    prev_macd = df['Close'].ewm(span=12).mean().iloc[-2] - df['Close'].ewm(span=26).mean().iloc[-2]
    prev_signal = (df['Close'].ewm(span=12).mean() - df['Close'].ewm(span=26).mean()).ewm(span=9).mean().iloc[-2]

    if prev_macd < prev_signal and macd > signal:
        alerts.append({
            'ticker': ticker,
            'type': 'MACD_BULLISH_CROSS',
            'message': f"{ticker} MACD bullish crossover",
            'value': macd - signal,
            'timestamp': datetime.now().isoformat()
        })
    elif prev_macd > prev_signal and macd < signal:
        alerts.append({
            'ticker': ticker,
            'type': 'MACD_BEARISH_CROSS',
            'message': f"{ticker} MACD bearish crossover",
            'value': macd - signal,
            'timestamp': datetime.now().isoformat()
        })

    return alerts


def save_data(ticker: str, df: pd.DataFrame):
    """Save fetched data to local storage."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    filepath = DATA_DIR / f"{ticker}.parquet"
    df.to_parquet(filepath)
    logger.info(f"Saved data for {ticker} to {filepath}")


def save_alerts(alerts: list):
    """Save alerts to file and optionally send notifications."""
    if not alerts:
        return

    ALERTS_FILE.parent.mkdir(parents=True, exist_ok=True)

    # Load existing alerts
    existing_alerts = []
    if ALERTS_FILE.exists():
        with open(ALERTS_FILE, 'r') as f:
            existing_alerts = json.load(f)

    # Append new alerts
    existing_alerts.extend(alerts)

    # Keep only last 1000 alerts
    existing_alerts = existing_alerts[-1000:]

    with open(ALERTS_FILE, 'w') as f:
        json.dump(existing_alerts, f, indent=2)

    logger.info(f"Saved {len(alerts)} new alerts")


def send_notification(alerts: list, config: dict):
    """Send notifications for alerts (placeholder for webhook/email integration)."""
    notifications = config.get('notifications', {})

    if not notifications.get('enabled', False):
        return

    webhook_url = notifications.get('webhook_url', '')
    if webhook_url:
        # Placeholder for webhook integration (Slack, Discord, etc.)
        try:
            import requests
            payload = {
                'text': f"Trading Alerts ({len(alerts)}):\n" + "\n".join([a['message'] for a in alerts])
            }
            # requests.post(webhook_url, json=payload)
            logger.info("Would send webhook notification (disabled)")
        except Exception as e:
            logger.error(f"Failed to send webhook: {e}")


def run_fetch(config: dict):
    """Fetch data for all watchlist tickers."""
    watchlist = config.get('watchlist', [])
    logger.info(f"Fetching data for {len(watchlist)} tickers")

    for ticker in watchlist:
        df = fetch_data(ticker)
        if df is not None:
            save_data(ticker, df)


def run_alerts(config: dict):
    """Check alerts for all watchlist tickers."""
    watchlist = config.get('watchlist', [])
    all_alerts = []

    logger.info(f"Checking alerts for {len(watchlist)} tickers")

    for ticker in watchlist:
        # Try to load cached data first
        data_file = DATA_DIR / f"{ticker}.parquet"
        if data_file.exists():
            df = pd.read_parquet(data_file)
        else:
            df = fetch_data(ticker)

        if df is not None:
            alerts = check_alerts(ticker, df, config)
            all_alerts.extend(alerts)

    if all_alerts:
        save_alerts(all_alerts)
        send_notification(all_alerts, config)
        for alert in all_alerts:
            logger.info(f"ALERT: {alert['message']}")
    else:
        logger.info("No alerts triggered")


def run_full(config: dict):
    """Run complete pipeline: fetch + alerts."""
    run_fetch(config)
    run_alerts(config)


def generate_report(config: dict) -> dict:
    """Generate a summary report of all watchlist assets."""
    watchlist = config.get('watchlist', [])
    report = {
        'generated_at': datetime.now().isoformat(),
        'assets': []
    }

    for ticker in watchlist:
        df = fetch_data(ticker, period="1mo")
        if df is None:
            continue

        current_price = df['Close'].iloc[-1]
        day_change = ((df['Close'].iloc[-1] - df['Close'].iloc[-2]) / df['Close'].iloc[-2]) * 100
        week_change = ((df['Close'].iloc[-1] - df['Close'].iloc[-5]) / df['Close'].iloc[-5]) * 100 if len(df) > 5 else 0
        rsi = calculate_rsi(df['Close'])
        macd, signal = calculate_macd(df['Close'])

        report['assets'].append({
            'ticker': ticker,
            'price': round(current_price, 2),
            'day_change': round(day_change, 2),
            'week_change': round(week_change, 2),
            'rsi': round(rsi, 1),
            'macd_signal': 'bullish' if macd > signal else 'bearish'
        })

    return report


def main():
    parser = argparse.ArgumentParser(description='PerfectStorm DPSS Data Pipeline')
    parser.add_argument('--mode', choices=['fetch', 'alerts', 'full', 'report'],
                       default='full', help='Pipeline mode')
    parser.add_argument('--config', type=str, help='Path to config file')

    args = parser.parse_args()

    # Load config
    if args.config:
        with open(args.config, 'r') as f:
            config = json.load(f)
    else:
        config = load_config()

    logger.info(f"Starting pipeline in {args.mode} mode")

    if args.mode == 'fetch':
        run_fetch(config)
    elif args.mode == 'alerts':
        run_alerts(config)
    elif args.mode == 'full':
        run_full(config)
    elif args.mode == 'report':
        report = generate_report(config)
        print(json.dumps(report, indent=2))

    logger.info("Pipeline completed")


if __name__ == "__main__":
    main()
