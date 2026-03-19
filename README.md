# PerfectStorm DPSS - Quantitative Trading Dashboard

A data-driven quantitative trading dashboard built with Streamlit. Features real-time market data, technical analysis, risk metrics, and automated alerts.

## Features

- **Real-time Market Data**: Price charts with candlesticks, volume, and moving averages
- **Technical Indicators**: RSI, MACD, Bollinger Bands, ATR
- **Risk Metrics**: Sharpe Ratio, Sortino Ratio, Max Drawdown, VaR, Beta
- **Trading Signals**: Multi-indicator signal generation (RSI, MACD, MA crossover, Bollinger)
- **Portfolio Analysis**: Correlation matrix, performance comparison, normalized returns
- **Automation**: Scheduled data fetching and alert system

## Quick Start

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Run the dashboard:
   ```bash
   streamlit run streamlit_app.py
   ```

3. Open http://localhost:8501 in your browser

## Automation Pipeline

The automation system provides scheduled data fetching and alerts.

### Run manually:
```bash
# Fetch latest data
python automation/data_pipeline.py --mode fetch

# Check for alerts
python automation/data_pipeline.py --mode alerts

# Full pipeline (fetch + alerts)
python automation/data_pipeline.py --mode full

# Generate report
python automation/data_pipeline.py --mode report
```

### Schedule with cron (every 15 min during market hours):
```cron
*/15 9-16 * * 1-5 cd /path/to/perfectstorm-dpss && python automation/data_pipeline.py --mode full
```

### Configuration

Edit `automation/config.json` to customize:

```json
{
  "watchlist": ["SPY", "QQQ", "AAPL", "TSLA", "BTC-USD"],
  "alert_rules": {
    "rsi_oversold": 30,
    "rsi_overbought": 70,
    "price_change_threshold": 5.0,
    "volume_spike_multiplier": 2.0
  },
  "notifications": {
    "enabled": false,
    "webhook_url": "https://hooks.slack.com/...",
    "email": ""
  }
}
```

## Alert Types

| Alert | Trigger |
|-------|---------|
| RSI Oversold | RSI < 30 |
| RSI Overbought | RSI > 70 |
| Price Spike | Daily move > 5% |
| Volume Spike | Volume > 2x 20-day average |
| MACD Crossover | MACD crosses signal line |

## Tech Stack

- **Frontend**: Streamlit
- **Data**: yfinance (Yahoo Finance API)
- **Visualization**: Plotly
- **Analysis**: pandas, numpy

## License

Apache 2.0
