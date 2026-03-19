import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
import json
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="PerfectStorm DPSS - Quant Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for dark quant aesthetic
st.markdown("""
<style>
    .metric-card {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        padding: 20px;
        border-radius: 10px;
        border-left: 4px solid #00d4ff;
    }
    .positive { color: #00ff88; }
    .negative { color: #ff4757; }
    .stMetric { background-color: #0e1117; border-radius: 5px; padding: 10px; }
</style>
""", unsafe_allow_html=True)

# ============== DATA CACHE & FETCHING ==============
@st.cache_data(ttl=300)  # Cache for 5 minutes
def fetch_market_data(ticker: str, period: str = "1y") -> pd.DataFrame:
    """Fetch historical market data from Yahoo Finance."""
    try:
        stock = yf.Ticker(ticker)
        df = stock.history(period=period)
        df.index = pd.to_datetime(df.index)
        return df
    except Exception as e:
        st.error(f"Error fetching data for {ticker}: {e}")
        return pd.DataFrame()

@st.cache_data(ttl=300)
def fetch_multiple_tickers(tickers: list, period: str = "1y") -> dict:
    """Fetch data for multiple tickers."""
    data = {}
    for ticker in tickers:
        data[ticker] = fetch_market_data(ticker, period)
    return data

# ============== TECHNICAL INDICATORS ==============
def calculate_sma(df: pd.DataFrame, window: int) -> pd.Series:
    """Simple Moving Average."""
    return df['Close'].rolling(window=window).mean()

def calculate_ema(df: pd.DataFrame, window: int) -> pd.Series:
    """Exponential Moving Average."""
    return df['Close'].ewm(span=window, adjust=False).mean()

def calculate_rsi(df: pd.DataFrame, window: int = 14) -> pd.Series:
    """Relative Strength Index."""
    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))

def calculate_macd(df: pd.DataFrame) -> tuple:
    """MACD indicator."""
    ema12 = df['Close'].ewm(span=12, adjust=False).mean()
    ema26 = df['Close'].ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()
    histogram = macd - signal
    return macd, signal, histogram

def calculate_bollinger_bands(df: pd.DataFrame, window: int = 20, std_dev: int = 2) -> tuple:
    """Bollinger Bands."""
    sma = df['Close'].rolling(window=window).mean()
    std = df['Close'].rolling(window=window).std()
    upper = sma + (std * std_dev)
    lower = sma - (std * std_dev)
    return upper, sma, lower

def calculate_atr(df: pd.DataFrame, window: int = 14) -> pd.Series:
    """Average True Range - volatility indicator."""
    high_low = df['High'] - df['Low']
    high_close = np.abs(df['High'] - df['Close'].shift())
    low_close = np.abs(df['Low'] - df['Close'].shift())
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    return tr.rolling(window=window).mean()

# ============== RISK METRICS ==============
def calculate_sharpe_ratio(returns: pd.Series, risk_free_rate: float = 0.05) -> float:
    """Calculate annualized Sharpe Ratio."""
    excess_returns = returns - (risk_free_rate / 252)
    if excess_returns.std() == 0:
        return 0
    return np.sqrt(252) * excess_returns.mean() / excess_returns.std()

def calculate_sortino_ratio(returns: pd.Series, risk_free_rate: float = 0.05) -> float:
    """Calculate Sortino Ratio (downside deviation only)."""
    excess_returns = returns - (risk_free_rate / 252)
    downside_returns = returns[returns < 0]
    if len(downside_returns) == 0 or downside_returns.std() == 0:
        return 0
    return np.sqrt(252) * excess_returns.mean() / downside_returns.std()

def calculate_max_drawdown(prices: pd.Series) -> float:
    """Calculate Maximum Drawdown."""
    peak = prices.expanding(min_periods=1).max()
    drawdown = (prices - peak) / peak
    return drawdown.min()

def calculate_var(returns: pd.Series, confidence: float = 0.95) -> float:
    """Value at Risk."""
    return np.percentile(returns, (1 - confidence) * 100)

def calculate_beta(stock_returns: pd.Series, market_returns: pd.Series) -> float:
    """Calculate Beta relative to market."""
    covariance = np.cov(stock_returns.dropna(), market_returns.dropna())[0][1]
    market_variance = market_returns.var()
    if market_variance == 0:
        return 0
    return covariance / market_variance

# ============== SIGNAL GENERATION ==============
def generate_signals(df: pd.DataFrame) -> pd.DataFrame:
    """Generate trading signals based on multiple indicators."""
    signals = pd.DataFrame(index=df.index)

    # RSI signals
    rsi = calculate_rsi(df)
    signals['RSI_Signal'] = np.where(rsi < 30, 1, np.where(rsi > 70, -1, 0))

    # MACD signals
    macd, signal, _ = calculate_macd(df)
    signals['MACD_Signal'] = np.where(macd > signal, 1, -1)

    # Moving Average Crossover
    sma20 = calculate_sma(df, 20)
    sma50 = calculate_sma(df, 50)
    signals['MA_Signal'] = np.where(sma20 > sma50, 1, -1)

    # Bollinger Band signals
    upper, middle, lower = calculate_bollinger_bands(df)
    signals['BB_Signal'] = np.where(df['Close'] < lower, 1,
                                    np.where(df['Close'] > upper, -1, 0))

    # Composite signal
    signals['Composite'] = signals[['RSI_Signal', 'MACD_Signal', 'MA_Signal', 'BB_Signal']].sum(axis=1)

    return signals

# ============== VISUALIZATION ==============
def create_candlestick_chart(df: pd.DataFrame, ticker: str, show_volume: bool = True) -> go.Figure:
    """Create an interactive candlestick chart with volume."""
    if show_volume:
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                           vertical_spacing=0.03, row_heights=[0.7, 0.3])
    else:
        fig = go.Figure()

    # Candlestick
    fig.add_trace(go.Candlestick(
        x=df.index,
        open=df['Open'],
        high=df['High'],
        low=df['Low'],
        close=df['Close'],
        name=ticker
    ), row=1 if show_volume else None, col=1 if show_volume else None)

    # Add moving averages
    sma20 = calculate_sma(df, 20)
    sma50 = calculate_sma(df, 50)

    fig.add_trace(go.Scatter(x=df.index, y=sma20, name='SMA 20',
                            line=dict(color='orange', width=1)),
                 row=1 if show_volume else None, col=1 if show_volume else None)
    fig.add_trace(go.Scatter(x=df.index, y=sma50, name='SMA 50',
                            line=dict(color='blue', width=1)),
                 row=1 if show_volume else None, col=1 if show_volume else None)

    # Bollinger Bands
    upper, middle, lower = calculate_bollinger_bands(df)
    fig.add_trace(go.Scatter(x=df.index, y=upper, name='BB Upper',
                            line=dict(color='gray', width=1, dash='dash')),
                 row=1 if show_volume else None, col=1 if show_volume else None)
    fig.add_trace(go.Scatter(x=df.index, y=lower, name='BB Lower',
                            line=dict(color='gray', width=1, dash='dash'),
                            fill='tonexty', fillcolor='rgba(128,128,128,0.1)'),
                 row=1 if show_volume else None, col=1 if show_volume else None)

    # Volume
    if show_volume:
        colors = ['red' if row['Open'] > row['Close'] else 'green'
                 for _, row in df.iterrows()]
        fig.add_trace(go.Bar(x=df.index, y=df['Volume'], name='Volume',
                            marker_color=colors), row=2, col=1)

    fig.update_layout(
        title=f'{ticker} Price Chart',
        yaxis_title='Price',
        xaxis_rangeslider_visible=False,
        template='plotly_dark',
        height=600
    )

    return fig

def create_indicator_chart(df: pd.DataFrame) -> go.Figure:
    """Create RSI and MACD indicator charts."""
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                       vertical_spacing=0.1, row_heights=[0.5, 0.5],
                       subplot_titles=('RSI', 'MACD'))

    # RSI
    rsi = calculate_rsi(df)
    fig.add_trace(go.Scatter(x=df.index, y=rsi, name='RSI',
                            line=dict(color='purple', width=2)), row=1, col=1)
    fig.add_hline(y=70, line_dash="dash", line_color="red", row=1, col=1)
    fig.add_hline(y=30, line_dash="dash", line_color="green", row=1, col=1)

    # MACD
    macd, signal, histogram = calculate_macd(df)
    fig.add_trace(go.Scatter(x=df.index, y=macd, name='MACD',
                            line=dict(color='blue', width=2)), row=2, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=signal, name='Signal',
                            line=dict(color='orange', width=2)), row=2, col=1)
    colors = ['green' if val >= 0 else 'red' for val in histogram]
    fig.add_trace(go.Bar(x=df.index, y=histogram, name='Histogram',
                        marker_color=colors), row=2, col=1)

    fig.update_layout(template='plotly_dark', height=400)
    return fig

# ============== PORTFOLIO SECTION ==============
def create_correlation_heatmap(data: dict) -> go.Figure:
    """Create correlation matrix heatmap."""
    returns_df = pd.DataFrame()
    for ticker, df in data.items():
        if not df.empty:
            returns_df[ticker] = df['Close'].pct_change()

    corr_matrix = returns_df.corr()

    fig = go.Figure(data=go.Heatmap(
        z=corr_matrix.values,
        x=corr_matrix.columns,
        y=corr_matrix.index,
        colorscale='RdBu',
        zmin=-1, zmax=1
    ))

    fig.update_layout(
        title='Asset Correlation Matrix',
        template='plotly_dark',
        height=400
    )
    return fig

# ============== MAIN APP ==============
def main():
    # Sidebar
    st.sidebar.title("PerfectStorm DPSS")
    st.sidebar.markdown("### Quantitative Trading Dashboard")

    # Ticker selection
    default_tickers = ["SPY", "QQQ", "AAPL", "MSFT", "GOOGL", "TSLA", "BTC-USD", "ETH-USD"]

    selected_tickers = st.sidebar.multiselect(
        "Select Assets",
        options=default_tickers + ["AMZN", "NVDA", "META", "AMD", "NFLX", "JPM", "GS", "BAC"],
        default=["SPY", "AAPL", "TSLA", "BTC-USD"]
    )

    custom_ticker = st.sidebar.text_input("Add Custom Ticker")
    if custom_ticker and custom_ticker.upper() not in selected_tickers:
        selected_tickers.append(custom_ticker.upper())

    # Time period
    period = st.sidebar.selectbox(
        "Time Period",
        options=["1mo", "3mo", "6mo", "1y", "2y", "5y"],
        index=3
    )

    # Refresh button
    if st.sidebar.button("Refresh Data"):
        st.cache_data.clear()
        st.rerun()

    # Auto-refresh toggle
    auto_refresh = st.sidebar.checkbox("Auto-refresh (5 min)", value=False)
    if auto_refresh:
        st.sidebar.info("Data refreshes every 5 minutes")

    # Main content
    st.title("PerfectStorm DPSS - Quantitative Trading Dashboard")

    if not selected_tickers:
        st.warning("Please select at least one asset from the sidebar.")
        return

    # Fetch data
    with st.spinner("Fetching market data..."):
        market_data = fetch_multiple_tickers(selected_tickers, period)

    # Primary ticker for detailed analysis
    primary_ticker = st.selectbox("Primary Asset for Analysis", selected_tickers)
    primary_data = market_data.get(primary_ticker, pd.DataFrame())

    if primary_data.empty:
        st.error(f"Could not fetch data for {primary_ticker}")
        return

    # ============== KEY METRICS ==============
    st.markdown("---")
    st.subheader("Key Metrics")

    returns = primary_data['Close'].pct_change().dropna()
    current_price = primary_data['Close'].iloc[-1]
    prev_price = primary_data['Close'].iloc[-2] if len(primary_data) > 1 else current_price
    daily_change = ((current_price - prev_price) / prev_price) * 100

    col1, col2, col3, col4, col5, col6 = st.columns(6)

    with col1:
        st.metric("Current Price", f"${current_price:.2f}", f"{daily_change:+.2f}%")
    with col2:
        sharpe = calculate_sharpe_ratio(returns)
        st.metric("Sharpe Ratio", f"{sharpe:.2f}")
    with col3:
        sortino = calculate_sortino_ratio(returns)
        st.metric("Sortino Ratio", f"{sortino:.2f}")
    with col4:
        max_dd = calculate_max_drawdown(primary_data['Close'])
        st.metric("Max Drawdown", f"{max_dd*100:.1f}%")
    with col5:
        var_95 = calculate_var(returns)
        st.metric("VaR (95%)", f"{var_95*100:.2f}%")
    with col6:
        volatility = returns.std() * np.sqrt(252) * 100
        st.metric("Annual Vol", f"{volatility:.1f}%")

    # ============== CHARTS ==============
    st.markdown("---")

    tab1, tab2, tab3, tab4 = st.tabs(["Price Chart", "Technical Indicators", "Signals", "Portfolio"])

    with tab1:
        fig_candle = create_candlestick_chart(primary_data, primary_ticker)
        st.plotly_chart(fig_candle, use_container_width=True)

    with tab2:
        fig_indicators = create_indicator_chart(primary_data)
        st.plotly_chart(fig_indicators, use_container_width=True)

        # Additional metrics
        col1, col2, col3 = st.columns(3)
        with col1:
            rsi = calculate_rsi(primary_data).iloc[-1]
            rsi_color = "Oversold" if rsi < 30 else "Overbought" if rsi > 70 else "Neutral"
            st.metric("Current RSI", f"{rsi:.1f}", rsi_color)
        with col2:
            atr = calculate_atr(primary_data).iloc[-1]
            st.metric("ATR (14)", f"${atr:.2f}")
        with col3:
            macd, signal, _ = calculate_macd(primary_data)
            macd_diff = macd.iloc[-1] - signal.iloc[-1]
            st.metric("MACD", f"{macd.iloc[-1]:.2f}", f"Signal: {macd_diff:+.2f}")

    with tab3:
        st.subheader("Trading Signals")
        signals = generate_signals(primary_data)

        # Current signal summary
        latest_signals = signals.iloc[-1]

        col1, col2, col3, col4, col5 = st.columns(5)

        signal_map = {1: ("BUY", "green"), 0: ("HOLD", "gray"), -1: ("SELL", "red")}

        with col1:
            sig = int(latest_signals['RSI_Signal'])
            label, color = signal_map[sig]
            st.markdown(f"**RSI Signal**")
            st.markdown(f":{color}[{label}]")
        with col2:
            sig = int(latest_signals['MACD_Signal'])
            label, color = signal_map[sig]
            st.markdown(f"**MACD Signal**")
            st.markdown(f":{color}[{label}]")
        with col3:
            sig = int(latest_signals['MA_Signal'])
            label, color = signal_map[sig]
            st.markdown(f"**MA Cross Signal**")
            st.markdown(f":{color}[{label}]")
        with col4:
            sig = int(latest_signals['BB_Signal'])
            label, color = signal_map[sig]
            st.markdown(f"**Bollinger Signal**")
            st.markdown(f":{color}[{label}]")
        with col5:
            composite = int(latest_signals['Composite'])
            if composite >= 2:
                st.markdown("**Composite Signal**")
                st.markdown(":green[STRONG BUY]")
            elif composite <= -2:
                st.markdown("**Composite Signal**")
                st.markdown(":red[STRONG SELL]")
            else:
                st.markdown("**Composite Signal**")
                st.markdown(f":gray[NEUTRAL ({composite:+d})]")

        # Signal history
        st.markdown("---")
        st.markdown("**Recent Signal History**")
        recent_signals = signals.tail(10).copy()
        recent_signals['Price'] = primary_data['Close'].tail(10)
        st.dataframe(recent_signals.style.format({'Price': '${:.2f}'}), use_container_width=True)

    with tab4:
        st.subheader("Portfolio Analysis")

        if len(selected_tickers) > 1:
            # Correlation heatmap
            fig_corr = create_correlation_heatmap(market_data)
            st.plotly_chart(fig_corr, use_container_width=True)

            # Performance comparison
            st.markdown("**Performance Comparison**")
            perf_data = []
            spy_data = market_data.get('SPY', pd.DataFrame())
            spy_returns = spy_data['Close'].pct_change().dropna() if not spy_data.empty else pd.Series()

            for ticker, df in market_data.items():
                if not df.empty:
                    ticker_returns = df['Close'].pct_change().dropna()
                    total_return = (df['Close'].iloc[-1] / df['Close'].iloc[0] - 1) * 100
                    sharpe = calculate_sharpe_ratio(ticker_returns)
                    max_dd = calculate_max_drawdown(df['Close']) * 100
                    beta = calculate_beta(ticker_returns, spy_returns) if not spy_returns.empty and ticker != 'SPY' else 1.0

                    perf_data.append({
                        'Ticker': ticker,
                        'Total Return': f"{total_return:.1f}%",
                        'Sharpe': f"{sharpe:.2f}",
                        'Max DD': f"{max_dd:.1f}%",
                        'Beta': f"{beta:.2f}" if ticker != 'SPY' else '-'
                    })

            perf_df = pd.DataFrame(perf_data)
            st.dataframe(perf_df, use_container_width=True, hide_index=True)

            # Normalized price chart
            st.markdown("**Normalized Price Performance**")
            fig_norm = go.Figure()
            for ticker, df in market_data.items():
                if not df.empty:
                    normalized = df['Close'] / df['Close'].iloc[0] * 100
                    fig_norm.add_trace(go.Scatter(x=df.index, y=normalized, name=ticker))

            fig_norm.update_layout(
                title='Normalized Performance (Base = 100)',
                yaxis_title='Normalized Price',
                template='plotly_dark',
                height=400
            )
            st.plotly_chart(fig_norm, use_container_width=True)
        else:
            st.info("Select multiple assets to view portfolio analysis.")

    # ============== DATA EXPORT ==============
    st.markdown("---")
    with st.expander("Export Data"):
        col1, col2 = st.columns(2)

        with col1:
            csv_data = primary_data.to_csv()
            st.download_button(
                label=f"Download {primary_ticker} Data (CSV)",
                data=csv_data,
                file_name=f"{primary_ticker}_data.csv",
                mime="text/csv"
            )

        with col2:
            signals_csv = generate_signals(primary_data).to_csv()
            st.download_button(
                label=f"Download {primary_ticker} Signals (CSV)",
                data=signals_csv,
                file_name=f"{primary_ticker}_signals.csv",
                mime="text/csv"
            )

    # ============== FOOTER ==============
    st.markdown("---")
    st.caption(f"Last updated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | Data source: Yahoo Finance")

    # Auto-refresh logic
    if auto_refresh:
        import time
        time.sleep(300)  # 5 minutes
        st.rerun()

if __name__ == "__main__":
    main()
