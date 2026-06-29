import yfinance as yf
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D

def analyze_stock(ticker: str, period: str = "6mo"):
    print(f"\n--- Analyzing {ticker.upper()} ---")

    stock = yf.Ticker(ticker)
    df = stock.history(period=period)

    if df.empty:
        print(f"No data found for '{ticker}'. Check the symbol and try again.")
        return

    # --- Indicators ---
    df["SMA20"] = df["Close"].rolling(20).mean()
    df["SMA50"] = df["Close"].rolling(50).mean()

    # RSI
    delta = df["Close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss
    df["RSI"] = 100 - (100 / (1 + rs))

    # --- Summary stats ---
    latest     = df["Close"].iloc[-1]
    prev       = df["Close"].iloc[-2]
    change_pct = (latest - prev) / prev * 100
    high_90    = df["Close"].max()
    low_90     = df["Close"].min()
    avg_vol    = df["Volume"].mean()
    rsi_val    = df["RSI"].iloc[-1]
    sma20_last = df["SMA20"].iloc[-1]
    sma50_last = df["SMA50"].iloc[-1]

    arrow = "▲" if change_pct >= 0 else "▼"
    print(f"  Price      : ${latest:.2f}  {arrow} {change_pct:+.2f}% today")
    print(f"  {period} High : ${high_90:.2f}   Low: ${low_90:.2f}")
    print(f"  Avg Volume : {avg_vol/1e6:.1f}M shares/day")
    print(f"  RSI (14)   : {rsi_val:.1f}  {'⚠ Overbought' if rsi_val > 70 else '⚠ Oversold' if rsi_val < 30 else '— Neutral'}")
    print(f"  SMA 20     : ${sma20_last:.2f}   SMA 50: ${sma50_last:.2f}")

    crossover = "Golden cross 🟢" if sma20_last > sma50_last else "Death cross 🔴"
    print(f"  MA Signal  : {crossover}")

    # --- Plot ---
    fig = plt.figure(figsize=(12, 8), facecolor="#0d1117")
    gs  = gridspec.GridSpec(3, 1, height_ratios=[3, 1, 1], hspace=0.08)

    ax1 = fig.add_subplot(gs[0])   # Price
    ax2 = fig.add_subplot(gs[1])   # Volume
    ax3 = fig.add_subplot(gs[2])   # RSI

    for ax in [ax1, ax2, ax3]:
        ax.set_facecolor("#0d1117")
        ax.tick_params(colors="#8b949e", labelsize=9)
        ax.yaxis.label.set_color("#8b949e")
        for spine in ax.spines.values():
            spine.set_edgecolor("#21262d")

    # Price + MAs
    ax1.plot(df.index, df["Close"],  color="#58a6ff", linewidth=1.5, label="Price")
    ax1.plot(df.index, df["SMA20"],  color="#ff7b72", linewidth=1,   linestyle="--", label="SMA 20")
    ax1.plot(df.index, df["SMA50"],  color="#3fb950", linewidth=1,   linestyle="--", label="SMA 50")
    ax1.fill_between(df.index, df["Close"], df["SMA20"],
                     where=df["Close"] >= df["SMA20"], alpha=0.07, color="#3fb950")
    ax1.fill_between(df.index, df["Close"], df["SMA20"],
                     where=df["Close"] <  df["SMA20"], alpha=0.07, color="#ff7b72")
    ax1.set_ylabel("Price (USD)", color="#8b949e")
    ax1.grid(axis="y", color="#21262d", linewidth=0.5)
    ax1.set_title(f"{ticker.upper()} — {period} Analysis", color="#e6edf3", fontsize=13, pad=10)
    legend_elements = [
        Line2D([0],[0], color="#58a6ff", lw=1.5, label="Price"),
        Line2D([0],[0], color="#ff7b72", lw=1, ls="--", label="SMA 20"),
        Line2D([0],[0], color="#3fb950", lw=1, ls="--", label="SMA 50"),
    ]
    ax1.legend(handles=legend_elements, facecolor="#161b22", edgecolor="#21262d",
               labelcolor="#e6edf3", fontsize=9)
    ax1.tick_params(labelbottom=False)

    # Volume
    colors = ["#3fb950" if c >= o else "#ff7b72"
              for c, o in zip(df["Close"], df["Open"])]
    ax2.bar(df.index, df["Volume"], color=colors, width=0.8, alpha=0.8)
    ax2.set_ylabel("Volume", color="#8b949e")
    ax2.grid(axis="y", color="#21262d", linewidth=0.5)
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x/1e6:.0f}M"))
    ax2.tick_params(labelbottom=False)

    # RSI
    ax3.plot(df.index, df["RSI"], color="#d2a8ff", linewidth=1.2)
    ax3.axhline(70, color="#ff7b72", linewidth=0.7, linestyle="--", alpha=0.7)
    ax3.axhline(30, color="#3fb950", linewidth=0.7, linestyle="--", alpha=0.7)
    ax3.fill_between(df.index, df["RSI"], 70,
                     where=df["RSI"] >= 70, alpha=0.15, color="#ff7b72")
    ax3.fill_between(df.index, df["RSI"], 30,
                     where=df["RSI"] <= 30, alpha=0.15, color="#3fb950")
    ax3.set_ylim(0, 100)
    ax3.set_ylabel("RSI", color="#8b949e")
    ax3.grid(axis="y", color="#21262d", linewidth=0.5)
    ax3.text(df.index[-1], 72, "Overbought", color="#ff7b72", fontsize=7, ha="right")
    ax3.text(df.index[-1], 32, "Oversold",   color="#3fb950", fontsize=7, ha="right")

    plt.savefig("stock_analysis.png",
                dpi=150, bbox_inches="tight", facecolor="#0d1117")
    plt.close()
    print(f"\n  Chart saved → stock_analysis.png")

# --- Run it ---
if __name__ == "__main__":
    analyze_stock("AAPL", period="6mo")
