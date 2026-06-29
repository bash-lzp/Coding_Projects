import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
import datetime

# Page configuration
st.set_page_config(
    page_title="AntiGravity Stock Analyzer Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom premium styling using CSS
st.markdown("""
<style>
    /* Dark Mode aesthetic overrides */
    .stApp {
        background-color: #0d1117;
        color: #e6edf3;
    }
    div[data-testid="stMetricValue"] {
        font-size: 28px;
        font-weight: bold;
        color: #58a6ff;
    }
    div[data-testid="stMetricDelta"] {
        font-size: 16px;
    }
    .css-1r6g72h {
        background-color: #161b22;
        border: 1px solid #21262d;
        border-radius: 6px;
        padding: 15px;
    }
    .news-card {
        background-color: #161b22;
        border: 1px solid #21262d;
        border-radius: 8px;
        padding: 16px;
        margin-bottom: 12px;
        transition: transform 0.2s;
    }
    .news-card:hover {
        transform: translateY(-2px);
        border-color: #30363d;
    }
    .sentiment-badge {
        display: inline-block;
        padding: 3px 8px;
        font-size: 11px;
        font-weight: 600;
        border-radius: 12px;
        margin-bottom: 8px;
    }
    .sentiment-positive {
        background-color: rgba(63, 185, 80, 0.15);
        color: #3fb950;
        border: 1px solid rgba(63, 185, 80, 0.3);
    }
    .sentiment-negative {
        background-color: rgba(248, 81, 73, 0.15);
        color: #f85149;
        border: 1px solid rgba(248, 81, 73, 0.3);
    }
    .sentiment-neutral {
        background-color: rgba(139, 148, 158, 0.15);
        color: #8b949e;
        border: 1px solid rgba(139, 148, 158, 0.3);
    }
</style>
""", unsafe_allow_html=True)

# Sentiment Heuristic Analysis Function
def analyze_sentiment(title: str) -> dict:
    pos_words = [
        "bullish", "upgrade", "outperform", "growth", "surpasses", "rises", "gain", 
        "beat", "positive", "strong", "higher", "profit", "record-breaking", "surges", 
        "soars", "win", "buy", "jump", "success", "optimistic", "boost", "leads"
    ]
    neg_words = [
        "bearish", "downgrade", "underperform", "decline", "falls", "loss", "miss", 
        "negative", "weak", "lower", "deficit", "plummets", "sinks", "warning", 
        "sell", "debt", "risk", "tumble", "slump", "concern", "drop", "failure"
    ]
    
    title_lower = title.lower()
    pos_count = sum(1 for w in pos_words if w in title_lower)
    neg_count = sum(1 for w in neg_words if w in title_lower)
    
    score = pos_count - neg_count
    if score > 0:
        return {"label": "Positive", "class": "sentiment-positive", "score": score}
    elif score < 0:
        return {"label": "Negative", "class": "sentiment-negative", "score": score}
    else:
        return {"label": "Neutral", "class": "sentiment-neutral", "score": score}

# Sidebar controls
st.sidebar.markdown("<h2 style='text-align: center; color: #58a6ff;'>Controls</h2>", unsafe_allow_html=True)

ticker = st.sidebar.text_input("Stock Ticker", value="AAPL").upper().strip()
period = st.sidebar.selectbox(
    "Analysis Timeframe", 
    options=["1mo", "3mo", "6mo", "1y", "2y", "5y"], 
    index=2
)

st.sidebar.markdown("### Technical Overlays")
show_bb = st.sidebar.checkbox("Bollinger Bands (20, 2)", value=True)
show_vwap = st.sidebar.checkbox("VWAP (Volume Weighted Avg)", value=True)
show_signals = st.sidebar.checkbox("Buy/Sell Signal Markers", value=True)

# Main Dashboard Content
st.markdown(f"<h1 style='color: #e6edf3;'>📈 {ticker} Stock Intelligence Dashboard</h1>", unsafe_allow_html=True)

if not ticker:
    st.info("Please enter a valid stock ticker symbol.")
else:
    # Fetch Stock Data
    with st.spinner(f"Retrieving market data for {ticker}..."):
        try:
            stock = yf.Ticker(ticker)
            df = stock.history(period=period)
        except Exception as e:
            df = pd.DataFrame()
            st.error(f"Error fetching data for ticker '{ticker}': {e}")
            
    if df.empty:
        st.warning(f"No market data found for ticker symbol '{ticker}'. Please verify the symbol and try again.")
    else:
        # Technical Indicator Calculations
        df["SMA20"] = df["Close"].rolling(20).mean()
        df["SMA50"] = df["Close"].rolling(50).mean()
        
        # Bollinger Bands
        df["BB_middle"] = df["Close"].rolling(20).mean()
        df["BB_std"] = df["Close"].rolling(20).std()
        df["BB_upper"] = df["BB_middle"] + 2 * df["BB_std"]
        df["BB_lower"] = df["BB_middle"] - 2 * df["BB_std"]
        
        # MACD
        ema12 = df["Close"].ewm(span=12, adjust=False).mean()
        ema26 = df["Close"].ewm(span=26, adjust=False).mean()
        df["MACD"] = ema12 - ema26
        df["MACD_signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
        df["MACD_hist"] = df["MACD"] - df["MACD_signal"]
        
        # RSI
        delta = df["Close"].diff()
        gain = delta.clip(lower=0).rolling(14).mean()
        loss = (-delta.clip(upper=0)).rolling(14).mean()
        rs = gain / loss
        df["RSI"] = 100 - (100 / (1 + rs))
        
        # VWAP (cumulative)
        df["VWAP"] = (df["Close"] * df["Volume"]).cumsum() / df["Volume"].cumsum()
        
        # Signals Generation (MACD crossover)
        df["Prev_MACD"] = df["MACD"].shift(1)
        df["Prev_Signal"] = df["MACD_signal"].shift(1)
        df["Buy_Sig"] = (df["MACD"] > df["MACD_signal"]) & (df["Prev_MACD"] <= df["Prev_Signal"])
        df["Sell_Sig"] = (df["MACD"] < df["MACD_signal"]) & (df["Prev_MACD"] >= df["Prev_Signal"])
        
        # Summary statistics calculations
        latest_close = df["Close"].iloc[-1]
        prev_close = df["Close"].iloc[-2]
        change_pct = (latest_close - prev_close) / prev_close * 100
        high_val = df["Close"].max()
        low_val = df["Close"].min()
        avg_vol = df["Volume"].mean()
        rsi_val = df["RSI"].iloc[-1]
        sma20_last = df["SMA20"].iloc[-1]
        sma50_last = df["SMA50"].iloc[-1]
        
        # Key Metrics Row
        col1, col2, col3, col4, col5 = st.columns(5)
        
        with col1:
            st.metric(
                label="Latest Close",
                value=f"${latest_close:.2f}",
                delta=f"{change_pct:+.2f}%",
                delta_color="normal"
            )
            
        with col2:
            st.metric(
                label="Period High",
                value=f"${high_val:.2f}"
            )
            
        with col3:
            st.metric(
                label="Period Low",
                value=f"${low_val:.2f}"
            )
            
        with col4:
            st.metric(
                label="Avg Daily Volume",
                value=f"{avg_vol/1e6:.2f}M"
            )
            
        with col5:
            crossover = "Golden cross 🟢" if sma20_last > sma50_last else "Death cross 🔴"
            st.metric(
                label="MA Trend Signal",
                value=crossover
            )

        # Plot Panel
        fig = plt.figure(figsize=(14, 12), facecolor="#0d1117")
        gs = gridspec.GridSpec(4, 1, height_ratios=[3, 1, 1, 1], hspace=0.15)
        
        ax1 = fig.add_subplot(gs[0])   # Price Chart
        ax2 = fig.add_subplot(gs[1])   # Volume Chart
        ax3 = fig.add_subplot(gs[2])   # MACD Chart
        ax4 = fig.add_subplot(gs[3])   # RSI Chart
        
        # Format axes background and grids
        for ax in [ax1, ax2, ax3, ax4]:
            ax.set_facecolor("#0d1117")
            ax.tick_params(colors="#8b949e", labelsize=9)
            ax.yaxis.label.set_color("#8b949e")
            ax.grid(color="#21262d", linewidth=0.5, linestyle=":")
            for spine in ax.spines.values():
                spine.set_edgecolor("#21262d")
        
        # 1. Price Chart with Overlays
        ax1.plot(df.index, df["Close"], color="#58a6ff", linewidth=1.8, label="Price")
        ax1.plot(df.index, df["SMA20"], color="#ff7b72", linewidth=1, linestyle="--", label="SMA 20")
        ax1.plot(df.index, df["SMA50"], color="#3fb950", linewidth=1, linestyle="--", label="SMA 50")
        
        if show_bb:
            ax1.plot(df.index, df["BB_upper"], color="#8b949e", linewidth=0.8, linestyle=":", alpha=0.8, label="Bollinger Bands")
            ax1.plot(df.index, df["BB_lower"], color="#8b949e", linewidth=0.8, linestyle=":", alpha=0.8)
            ax1.fill_between(df.index, df["BB_lower"], df["BB_upper"], color="#8b949e", alpha=0.03)
            
        if show_vwap:
            ax1.plot(df.index, df["VWAP"], color="#d2a8ff", linewidth=1.2, label="VWAP")
            
        if show_signals:
            # Filter and plot buy/sell signal markers
            buy_sigs = df[df["Buy_Sig"]]
            sell_sigs = df[df["Sell_Sig"]]
            ax1.scatter(buy_sigs.index, buy_sigs["Close"], color="#3fb950", marker="^", s=80, label="Buy (MACD Crossover)", zorder=5)
            ax1.scatter(sell_sigs.index, sell_sigs["Close"], color="#f85149", marker="v", s=80, label="Sell (MACD Crossunder)", zorder=5)
            
        ax1.set_ylabel("Price (USD)")
        ax1.set_title(f"{ticker.upper()} Price Action & Trend Indicators", color="#e6edf3", fontsize=14, pad=12)
        ax1.legend(facecolor="#161b22", edgecolor="#21262d", labelcolor="#e6edf3", fontsize=9, loc="upper left")
        ax1.tick_params(labelbottom=False)
        
        # 2. Volume Chart
        vol_colors = ["#3fb950" if c >= o else "#f85149" for c, o in zip(df["Close"], df["Open"])]
        ax2.bar(df.index, df["Volume"], color=vol_colors, width=0.8, alpha=0.8)
        ax2.set_ylabel("Volume")
        ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x/1e6:.0f}M"))
        ax2.tick_params(labelbottom=False)
        
        # 3. MACD Chart
        ax3.plot(df.index, df["MACD"], color="#58a6ff", linewidth=1.2, label="MACD")
        ax3.plot(df.index, df["MACD_signal"], color="#d2a8ff", linewidth=1.0, linestyle="--", label="Signal")
        
        # Color coded histogram bars
        hist_colors = ["#3fb950" if h >= 0 else "#f85149" for h in df["MACD_hist"]]
        ax3.bar(df.index, df["MACD_hist"], color=hist_colors, width=0.8, alpha=0.5, label="Histogram")
        ax3.set_ylabel("MACD")
        ax3.legend(facecolor="#161b22", edgecolor="#21262d", labelcolor="#e6edf3", fontsize=8, loc="upper left")
        ax3.tick_params(labelbottom=False)
        
        # 4. RSI Chart
        ax4.plot(df.index, df["RSI"], color="#e3b341", linewidth=1.2, label="RSI (14)")
        ax4.axhline(70, color="#f85149", linewidth=0.7, linestyle="--", alpha=0.8)
        ax4.axhline(30, color="#3fb950", linewidth=0.7, linestyle="--", alpha=0.8)
        ax4.fill_between(df.index, df["RSI"], 70, where=df["RSI"] >= 70, alpha=0.15, color="#f85149")
        ax4.fill_between(df.index, df["RSI"], 30, where=df["RSI"] <= 30, alpha=0.15, color="#3fb950")
        ax4.set_ylim(0, 100)
        ax4.set_ylabel("RSI")
        rsi_label = f"RSI: {rsi_val:.1f} ({'Overbought' if rsi_val > 70 else 'Oversold' if rsi_val < 30 else 'Neutral'})"
        ax4.text(df.index[0], 85, rsi_label, color="#e6edf3", fontsize=9, bbox=dict(facecolor='#161b22', alpha=0.8, edgecolor='#21262d'))
        
        st.pyplot(fig)
        
        # News and Sentiment Dashboard Sections
        st.markdown("<hr style='border-color: #21262d;'>", unsafe_allow_html=True)
        
        news_col, sentiment_summary_col = st.columns([2, 1])
        
        with news_col:
            st.markdown(f"### 📰 Real-Time News Feed for {ticker}")
            
            try:
                news_items = stock.news
            except Exception:
                news_items = []
                
            if not news_items:
                st.info("No current news updates found for this ticker symbol.")
            else:
                sentiments = []
                for item in news_items[:6]:  # Show top 6 news items
                    title = item.get("title", "")
                    link = item.get("link", "#")
                    publisher = item.get("publisher", "Unknown")
                    pub_time_ts = item.get("providerPublishTime", 0)
                    
                    pub_time = datetime.datetime.fromtimestamp(pub_time_ts).strftime('%Y-%m-%d %H:%M')
                    
                    sentiment = analyze_sentiment(title)
                    sentiments.append(sentiment["label"])
                    
                    st.markdown(f"""
                    <div class="news-card">
                        <span class="sentiment-badge {sentiment['class']}">{sentiment['label']} Sentiment</span>
                        <h4 style="margin: 4px 0;"><a href="{link}" target="_blank" style="color: #58a6ff; text-decoration: none;">{title}</a></h4>
                        <div style="font-size: 12px; color: #8b949e; margin-top: 8px;">
                            <span>Source: <b>{publisher}</b></span> &nbsp;•&nbsp; <span>Published: {pub_time}</span>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                    
        with sentiment_summary_col:
            st.markdown("### 📊 News Sentiment Summary")
            
            if not news_items:
                st.info("No news sentiment summary data available.")
            else:
                # Aggregate sentiments
                sent_labels = [analyze_sentiment(item.get("title", ""))["label"] for item in news_items]
                total = len(sent_labels)
                pos = sent_labels.count("Positive")
                neg = sent_labels.count("Negative")
                neu = sent_labels.count("Neutral")
                
                pos_pct = (pos / total) * 100 if total > 0 else 0
                neg_pct = (neg / total) * 100 if total > 0 else 0
                neu_pct = (neu / total) * 100 if total > 0 else 0
                
                # Sentiment Score calculation
                overall_score = (pos - neg) / total if total > 0 else 0
                if overall_score > 0.1:
                    overall_sentiment = "Mostly Bullish / Positive"
                    overall_class = "color: #3fb950;"
                elif overall_score < -0.1:
                    overall_sentiment = "Mostly Bearish / Negative"
                    overall_class = "color: #f85149;"
                else:
                    overall_sentiment = "Neutral / Mixed"
                    overall_class = "color: #8b949e;"
                    
                st.markdown(f"""
                <div style="background-color: #161b22; border: 1px solid #21262d; border-radius: 8px; padding: 20px; text-align: center;">
                    <h5 style="margin-top: 0; color: #8b949e;">OVERALL NEWS SENTIMENT</h5>
                    <h2 style="{overall_class} font-weight: bold; margin: 10px 0;">{overall_sentiment}</h2>
                    <p style="font-size: 13px; color: #8b949e; margin-bottom: 20px;">Analyzed across {total} recent news articles</p>
                    
                    <div style="text-align: left; margin-top: 15px;">
                        <div style="display: flex; justify-content: space-between; font-size: 13px; margin-bottom: 4px;">
                            <span>🟢 Positive</span>
                            <span>{pos_pct:.1f}% ({pos})</span>
                        </div>
                        <div style="background-color: #30363d; height: 6px; border-radius: 3px; margin-bottom: 12px; overflow: hidden;">
                            <div style="background-color: #3fb950; width: {pos_pct}%; height: 100%;"></div>
                        </div>
                        
                        <div style="display: flex; justify-content: space-between; font-size: 13px; margin-bottom: 4px;">
                            <span>⚪ Neutral</span>
                            <span>{neu_pct:.1f}% ({neu})</span>
                        </div>
                        <div style="background-color: #30363d; height: 6px; border-radius: 3px; margin-bottom: 12px; overflow: hidden;">
                            <div style="background-color: #8b949e; width: {neu_pct}%; height: 100%;"></div>
                        </div>
                        
                        <div style="display: flex; justify-content: space-between; font-size: 13px; margin-bottom: 4px;">
                            <span>🔴 Negative</span>
                            <span>{neg_pct:.1f}% ({neg})</span>
                        </div>
                        <div style="background-color: #30363d; height: 6px; border-radius: 3px; margin-bottom: 12px; overflow: hidden;">
                            <div style="background-color: #f85149; width: {neg_pct}%; height: 100%;"></div>
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
