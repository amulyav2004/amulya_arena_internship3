"""
PROJECT 4: FINANCIAL MARKET ANALYSIS
========================================
Stock market & portfolio analytics:
- Multi-stock price simulation (OHLC)
- Moving averages & technical indicators
- Portfolio optimization (Sharpe Ratio)
- Volatility & risk analysis
- Correlation matrix
- Return distributions
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler
import warnings, os, json
warnings.filterwarnings('ignore')

OUT = os.path.join(os.path.dirname(__file__), 'visualizations')
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({'figure.facecolor': '#060b14', 'axes.facecolor': '#0d1520',
                     'axes.labelcolor': '#c8d8e8', 'xtick.color': '#c8d8e8',
                     'ytick.color': '#c8d8e8', 'text.color': 'white',
                     'grid.color': '#142030', 'figure.dpi': 120})

COLORS = ['#00ff88','#ff4466','#ffbb00','#44aaff','#ff88ff','#00dddd','#ff6600']

# ── Generate Stock Data ────────────────────────────────────────────────────────
np.random.seed(99)
stocks = {
    'RELIANCE': {'start': 2400, 'drift': 0.0003, 'vol': 0.018},
    'TCS':      {'start': 3600, 'drift': 0.0004, 'vol': 0.015},
    'HDFC':     {'start': 1600, 'drift': 0.0002, 'vol': 0.020},
    'INFOSYS':  {'start': 1400, 'drift': 0.0005, 'vol': 0.017},
    'WIPRO':    {'start':  450, 'drift': 0.0001, 'vol': 0.022},
    'BAJAJ':    {'start': 7200, 'drift': 0.0006, 'vol': 0.025},
    'ITC':      {'start':  420, 'drift': 0.0002, 'vol': 0.013},
}
dates = pd.bdate_range('2023-01-01', '2024-12-31')
price_data = {}
for sym, p in stocks.items():
    shocks = np.random.normal(p['drift'], p['vol'], len(dates))
    prices = p['start'] * np.exp(np.cumsum(shocks))
    price_data[sym] = prices

prices_df = pd.DataFrame(price_data, index=dates)
returns_df = prices_df.pct_change().dropna()
prices_df.reset_index().rename(columns={'index':'Date'}).to_csv(
    os.path.join(os.path.dirname(__file__), 'datasets', 'stock_prices.csv'), index=False)
returns_df.reset_index().rename(columns={'index':'Date'}).to_csv(
    os.path.join(os.path.dirname(__file__), 'datasets', 'stock_returns.csv'), index=False)
print(f"Financial datasets: {prices_df.shape}, {returns_df.shape}")

# ── VIZ 1: Multi-Stock Price Chart with MA ────────────────────────────────────
fig, axes = plt.subplots(3, 3, figsize=(16, 12))
axes = axes.flatten()
for idx, (sym, color) in enumerate(zip(stocks.keys(), COLORS)):
    ax = axes[idx]
    price = prices_df[sym]
    ma20 = price.rolling(20).mean()
    ma50 = price.rolling(50).mean()
    ax.plot(price.index, price, color=color, lw=1.2, alpha=0.8, label=sym)
    ax.plot(price.index, ma20, color='white', lw=1, ls='--', alpha=0.7, label='MA20')
    ax.plot(price.index, ma50, color='yellow', lw=1, ls='--', alpha=0.7, label='MA50')
    ax.fill_between(price.index, ma20, ma50, alpha=0.1, color=color)
    ax.set_title(f'{sym}', fontsize=11, fontweight='bold', color=color)
    ax.set_ylabel('Price (₹)', fontsize=9)
    ax.tick_params(axis='x', rotation=30, labelsize=7)
    ax.legend(fontsize=7)
    for sp in ax.spines.values(): sp.set_visible(False)

# Use last subplot for portfolio summary
ax = axes[-1]
normalized = prices_df / prices_df.iloc[0] * 100
for sym, color in zip(stocks.keys(), COLORS):
    ax.plot(normalized.index, normalized[sym], color=color, lw=1.5, label=sym)
ax.set_title('Normalized Portfolio\n(Base=100)', fontsize=11, fontweight='bold')
ax.legend(fontsize=7); ax.set_ylabel('Index Value')
ax.tick_params(axis='x', rotation=30, labelsize=7)
for sp in ax.spines.values(): sp.set_visible(False)

fig.suptitle(' Stock Price Trends with Moving Averages', fontsize=17, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{OUT}/16_stock_price_trends.png', bbox_inches='tight', facecolor='#060b14')
plt.close()
print(" Viz 16: Stock Price Trends")

# ── VIZ 2: Correlation Heatmap ────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
corr = returns_df.corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='RdYlGn',
            ax=axes[0], vmin=-1, vmax=1, linewidths=0.5,
            cbar_kws={'label':'Correlation'})
axes[0].set_title('Return Correlation Matrix', fontsize=14, fontweight='bold')

# Volatility comparison
vol = returns_df.std() * np.sqrt(252) * 100
ret = returns_df.mean() * 252 * 100
axes[1].scatter(vol, ret, c=COLORS[:len(stocks)], s=200, edgecolors='white', zorder=5)
for sym, v, r in zip(stocks.keys(), vol, ret):
    axes[1].annotate(sym, xy=(v, r), xytext=(v+0.3, r+0.5), fontsize=9, color='white')
axes[1].axhline(0, color='gray', ls='--', lw=1)
axes[1].set_xlabel('Annual Volatility (%)'); axes[1].set_ylabel('Annual Return (%)')
axes[1].set_title('Risk-Return Profile', fontsize=14, fontweight='bold')
for sp in axes[1].spines.values(): sp.set_visible(False)
fig.suptitle(' Portfolio Risk Analysis', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{OUT}/17_risk_correlation.png', bbox_inches='tight', facecolor='#060b14')
plt.close()
print(" Viz 17: Risk & Correlation")

# ── VIZ 3: Return Distributions ──────────────────────────────────────────────
fig, axes = plt.subplots(2, 4, figsize=(16, 7))
axes = axes.flatten()
for idx, (sym, color) in enumerate(zip(stocks.keys(), COLORS)):
    ax = axes[idx]
    r = returns_df[sym] * 100
    ax.hist(r, bins=40, color=color, alpha=0.75, edgecolor='none', density=True)
    from scipy.stats import norm
    mu, std = r.mean(), r.std()
    x = np.linspace(r.min(), r.max(), 100)
    ax.plot(x, norm.pdf(x, mu, std), color='white', lw=1.5)
    ax.set_title(f'{sym}\nμ={mu:.2f}% σ={std:.2f}%', fontsize=10, fontweight='bold', color=color)
    ax.set_xlabel('Daily Return (%)', fontsize=8)
    for sp in ax.spines.values(): sp.set_visible(False)
axes[-1].axis('off')
fig.suptitle(' Daily Return Distributions', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{OUT}/18_return_distributions.png', bbox_inches='tight', facecolor='#060b14')
plt.close()
print("Viz 18: Return Distributions")

# ── VIZ 4: Portfolio Optimization ─────────────────────────────────────────────
np.random.seed(42)
n_portfolios = 3000
results = np.zeros((3, n_portfolios))
weights_list = []
for i in range(n_portfolios):
    w = np.random.random(len(stocks))
    w /= w.sum()
    weights_list.append(w)
    ret_p = np.dot(w, returns_df.mean()) * 252
    cov    = returns_df.cov() * 252
    vol_p  = np.sqrt(np.dot(w.T, np.dot(cov, w)))
    results[0, i] = vol_p * 100
    results[1, i] = ret_p * 100
    results[2, i] = ret_p / vol_p  # Sharpe

best_idx   = results[2].argmax()
best_w     = weights_list[best_idx]
fig, axes  = plt.subplots(1, 2, figsize=(14, 6))
sc = axes[0].scatter(results[0], results[1], c=results[2], cmap='plasma',
                     alpha=0.5, s=8, edgecolors='none')
axes[0].scatter(results[0, best_idx], results[1, best_idx],
                color='gold', s=250, zorder=10, marker='*', label=f'Optimal (Sharpe={results[2,best_idx]:.2f})')
plt.colorbar(sc, ax=axes[0], label='Sharpe Ratio')
axes[0].set_xlabel('Volatility (%)'); axes[0].set_ylabel('Return (%)')
axes[0].set_title('Efficient Frontier', fontsize=14, fontweight='bold')
axes[0].legend(); 
for sp in axes[0].spines.values(): sp.set_visible(False)

axes[1].pie(best_w, labels=list(stocks.keys()), autopct='%1.1f%%',
            colors=COLORS, wedgeprops=dict(edgecolor='#060b14', linewidth=2), startangle=90)
axes[1].set_title(f'Optimal Portfolio Allocation\nSharpe={results[2,best_idx]:.2f}', fontsize=14, fontweight='bold')
fig.suptitle(' Portfolio Optimization (Markowitz)', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{OUT}/19_portfolio_optimization.png', bbox_inches='tight', facecolor='#060b14')
plt.close()
print(" Viz 19: Portfolio Optimization")

# ── VIZ 5: Cumulative Returns & Drawdown ─────────────────────────────────────
cum_ret = (1 + returns_df).cumprod()
fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
for sym, color in zip(stocks.keys(), COLORS):
    axes[0].plot(cum_ret.index, cum_ret[sym], color=color, lw=1.8, label=sym)
axes[0].set_title('Cumulative Returns (2023–2024)', fontsize=14, fontweight='bold')
axes[0].set_ylabel('Cumulative Return'); axes[0].legend(ncol=4, fontsize=8)
axes[0].axhline(1, color='gray', ls='--', lw=1)
for sp in axes[0].spines.values(): sp.set_visible(False)

# Drawdown for best performer
best_stock = (cum_ret.iloc[-1]).idxmax()
peak = cum_ret[best_stock].cummax()
drawdown = (cum_ret[best_stock] - peak) / peak * 100
axes[1].fill_between(cum_ret.index, drawdown, 0, color=COLORS[1], alpha=0.7)
axes[1].plot(cum_ret.index, drawdown, color=COLORS[1], lw=1)
axes[1].set_title(f'Max Drawdown: {best_stock}', fontsize=14, fontweight='bold')
axes[1].set_ylabel('Drawdown (%)')
for sp in axes[1].spines.values(): sp.set_visible(False)
fig.suptitle(' Cumulative Returns & Drawdown Analysis', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{OUT}/20_cumulative_drawdown.png', bbox_inches='tight', facecolor='#060b14')
plt.close()
print(" Viz 20: Cumulative Returns & Drawdown")

# ── Summary ───────────────────────────────────────────────────────────────────
annual_returns = {s: round((prices_df[s].iloc[-1]/prices_df[s].iloc[0]-1)*100, 2) for s in stocks}
summary = {
    'project': 'Financial Market Analysis',
    'stocks_analyzed': len(stocks),
    'trading_days': len(dates),
    'best_performer': max(annual_returns, key=annual_returns.get),
    'best_return_pct': max(annual_returns.values()),
    'worst_performer': min(annual_returns, key=annual_returns.get),
    'worst_return_pct': min(annual_returns.values()),
    'optimal_sharpe_ratio': round(results[2, best_idx], 3),
    'optimal_portfolio_return_pct': round(results[1, best_idx], 2),
    'optimal_portfolio_volatility_pct': round(results[0, best_idx], 2),
    'annual_returns': annual_returns,
}
with open(os.path.join(os.path.dirname(__file__), 'summary.json'), 'w') as f:
    json.dump(summary, f, indent=2)

print("\n" + "="*55)
print("   PROJECT 4: FINANCIAL ANALYSIS — SUMMARY")
print("="*55)
for k, v in summary.items():
    if k != 'annual_returns':
        print(f"  {k:<40}: {v}")
print("\n  Annual Returns:")
for s, r in annual_returns.items():
    print(f"    {s:<12}: {r:+.2f}%")
print(f"\n   5 visualizations saved to: {OUT}")
