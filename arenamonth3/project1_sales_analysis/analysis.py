# -*- coding: utf-8 -*-
"""
PROJECT 1: BUSINESS SALES ANALYSIS
====================================
Comprehensive retail sales analysis including:
- Time series trend analysis
- Product category performance
- Customer RFM segmentation
- Revenue forecasting
- Regional performance
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import warnings, os, json
warnings.filterwarnings('ignore')

OUT = os.path.join(os.path.dirname(__file__), 'visualizations')
os.makedirs(OUT, exist_ok=True)

sns.set_theme(style='darkgrid', palette='husl')
plt.rcParams.update({'figure.facecolor': '#0f0f1a', 'axes.facecolor': '#1a1a2e',
                     'axes.labelcolor': 'white', 'xtick.color': 'white',
                     'ytick.color': 'white', 'text.color': 'white',
                     'grid.color': '#333355', 'figure.dpi': 120})

COLORS = ['#6c63ff','#ff6584','#43aa8b','#f9c74f','#90e0ef','#ff9f1c','#2ec4b6']

# ── Generate Synthetic Dataset ────────────────────────────────────────────────
np.random.seed(42)
n = 5000
dates = pd.date_range('2023-01-01', '2024-12-31', periods=n)
categories = ['Electronics','Clothing','Home & Garden','Sports','Books','Beauty','Toys']
regions    = ['North','South','East','West','Central']
products   = {
    'Electronics': ['Laptop','Smartphone','Tablet','Headphones','Camera'],
    'Clothing':    ['T-Shirt','Jeans','Dress','Jacket','Sneakers'],
    'Home & Garden':['Sofa','Table','Lamp','Curtains','Cookware'],
    'Sports':      ['Cricket Bat','Football','Yoga Mat','Dumbbells','Cycle'],
    'Books':       ['Fiction','Non-Fiction','Academic','Comics','Biography'],
    'Beauty':      ['Perfume','Lipstick','Moisturizer','Shampoo','Serum'],
    'Toys':        ['LEGO','Board Game','Doll','RC Car','Puzzle'],
}
cat_arr  = np.random.choice(categories, n, p=[0.25,0.20,0.15,0.15,0.10,0.10,0.05])
prod_arr = [np.random.choice(products[c]) for c in cat_arr]
base_price = {'Electronics':45000,'Clothing':2500,'Home & Garden':8000,
              'Sports':3500,'Books':500,'Beauty':1200,'Toys':1800}
price_arr  = [base_price[c] * (0.7 + np.random.random()*0.6) for c in cat_arr]
qty_arr    = np.random.randint(1, 6, n)
seasonal   = 1 + 0.3*np.sin(2*np.pi*(dates.month-1)/12)
sales_arr  = [p*q*s for p,q,s in zip(price_arr, qty_arr, seasonal)]

df = pd.DataFrame({
    'OrderID':    [f'ORD{i:05d}' for i in range(n)],
    'OrderDate':  dates,
    'CustomerID': [f'CUST{np.random.randint(1,501):04d}' for _ in range(n)],
    'Category':   cat_arr,
    'Product':    prod_arr,
    'Region':     np.random.choice(regions, n),
    'Quantity':   qty_arr,
    'UnitPrice':  np.round(price_arr, 2),
    'Sales':      np.round(sales_arr, 2),
    'Discount':   np.round(np.random.uniform(0, 0.3, n), 2),
    'Profit':     np.round([s*np.random.uniform(0.1,0.45) for s in sales_arr], 2),
})
df.to_csv(os.path.join(os.path.dirname(__file__), 'datasets', 'sales_data.csv'), index=False)
print(f"[OK] Sales dataset created: {df.shape}")

# ── Analysis ──────────────────────────────────────────────────────────────────
df['OrderDate'] = pd.to_datetime(df['OrderDate'])
df['Month']  = df['OrderDate'].dt.to_period('M')
df['Year']   = df['OrderDate'].dt.year
df['DayOfWeek'] = df['OrderDate'].dt.day_name()

monthly_sales  = df.groupby('Month')['Sales'].sum().reset_index()
monthly_sales['Month_str'] = monthly_sales['Month'].astype(str)

cat_perf = df.groupby('Category').agg(
    Revenue=('Sales','sum'), Orders=('OrderID','count'),
    AvgOrder=('Sales','mean'), Profit=('Profit','sum')).reset_index()

region_sales = df.groupby('Region')['Sales'].sum().reset_index()

# RFM
max_date = df['OrderDate'].max()
rfm = df.groupby('CustomerID').agg(
    Recency  = ('OrderDate', lambda x: (max_date-x.max()).days),
    Frequency= ('OrderID','count'),
    Monetary = ('Sales','sum')).reset_index()
scaler = StandardScaler()
rfm_scaled = scaler.fit_transform(rfm[['Recency','Frequency','Monetary']])
rfm['Segment'] = KMeans(n_clusters=4, random_state=42, n_init=10).fit_predict(rfm_scaled)
champion_seg = int(rfm.groupby('Segment')['Monetary'].mean().idxmax())
atrisk_seg   = int(rfm.groupby('Segment')['Recency'].mean().idxmax())
seg_names = {champion_seg: 'Champions', atrisk_seg: 'At-Risk'}
rfm['SegmentName'] = rfm['Segment'].map(lambda x: seg_names.get(x, f'Cluster {x+1}'))

dow_sales = df.groupby('DayOfWeek')['Sales'].mean().reindex(
    ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday'])

# ── VIZ 1: Monthly Revenue Trend ──────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(14,5))
x = range(len(monthly_sales))
ax.fill_between(x, monthly_sales['Sales']/1e5, alpha=0.3, color=COLORS[0])
ax.plot(x, monthly_sales['Sales']/1e5, color=COLORS[0], lw=2.5, marker='o', markersize=4)
ax.set_xticks(x[::3])
ax.set_xticklabels(monthly_sales['Month_str'].iloc[::3], rotation=45, ha='right')
ax.set_title('📈 Monthly Revenue Trend (2023–2024)', fontsize=16, fontweight='bold', pad=15)
ax.set_ylabel('Revenue (₹ Lakhs)', fontsize=12)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v,_: f'₹{v:.1f}L'))
for spine in ax.spines.values(): spine.set_visible(False)
plt.tight_layout()
plt.savefig(f'{OUT}/01_monthly_revenue_trend.png', bbox_inches='tight', facecolor='#0f0f1a')
plt.close()
print("[OK] Viz 1: Monthly Revenue Trend")

# ── VIZ 2: Category Performance ───────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
cat_sorted = cat_perf.sort_values('Revenue', ascending=True)
bars = axes[0].barh(cat_sorted['Category'], cat_sorted['Revenue']/1e5,
                    color=COLORS[:len(cat_sorted)], edgecolor='none')
for bar, val in zip(bars, cat_sorted['Revenue']/1e5):
    axes[0].text(val+0.5, bar.get_y()+bar.get_height()/2,
                 f'₹{val:.1f}L', va='center', fontsize=10, color='white')
axes[0].set_title('Revenue by Category', fontsize=14, fontweight='bold')
axes[0].set_xlabel('Revenue (₹ Lakhs)')
for sp in axes[0].spines.values(): sp.set_visible(False)

wedges, texts, autotexts = axes[1].pie(
    cat_perf['Revenue'], labels=cat_perf['Category'],
    autopct='%1.1f%%', colors=COLORS, startangle=140,
    wedgeprops=dict(edgecolor='#0f0f1a', linewidth=2))
for t in autotexts: t.set_color('white'); t.set_fontsize(9)
axes[1].set_title('Revenue Share Distribution', fontsize=14, fontweight='bold')
fig.suptitle('🛒 Category Performance Analysis', fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(f'{OUT}/02_category_performance.png', bbox_inches='tight', facecolor='#0f0f1a')
plt.close()
print("[OK] Viz 2: Category Performance")

# ── VIZ 3: RFM Customer Segmentation ─────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
seg_counts = rfm['SegmentName'].value_counts()
colors_seg = [COLORS[i] for i in range(len(seg_counts))]
axes[0].bar(seg_counts.index, seg_counts.values, color=colors_seg, edgecolor='none')
axes[0].set_title('Customer Segments Distribution', fontsize=14, fontweight='bold')
axes[0].set_ylabel('Number of Customers')
for sp in axes[0].spines.values(): sp.set_visible(False)

sc = axes[1].scatter(rfm['Recency'], rfm['Monetary']/1e4, c=rfm['Segment'],
                     cmap='plasma', alpha=0.6, s=40, edgecolors='none')
axes[1].set_xlabel('Recency (days)')
axes[1].set_ylabel('Monetary Value (₹ Ten Thousands)')
axes[1].set_title('RFM Scatter: Recency vs Monetary', fontsize=14, fontweight='bold')
plt.colorbar(sc, ax=axes[1], label='Segment')
for sp in axes[1].spines.values(): sp.set_visible(False)
fig.suptitle('👥 Customer RFM Segmentation', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{OUT}/03_rfm_customer_segmentation.png', bbox_inches='tight', facecolor='#0f0f1a')
plt.close()
print("[OK] Viz 3: RFM Segmentation")

# ── VIZ 4: Regional Heatmap ───────────────────────────────────────────────────
pivot = df.pivot_table(values='Sales', index='Region', columns='Category', aggfunc='sum', fill_value=0)
fig, ax = plt.subplots(figsize=(14, 5))
sns.heatmap(pivot/1e5, annot=True, fmt='.1f', cmap='viridis', ax=ax,
            linewidths=0.5, linecolor='#0f0f1a', cbar_kws={'label':'Revenue (₹ Lakhs)'})
ax.set_title('🗺️ Regional × Category Revenue Heatmap (₹ Lakhs)', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{OUT}/04_regional_heatmap.png', bbox_inches='tight', facecolor='#0f0f1a')
plt.close()
print("[OK] Viz 4: Regional Heatmap")

# ── VIZ 5: Day-of-Week & Top Products ─────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].bar(dow_sales.index, dow_sales.values/1e4, color=COLORS, edgecolor='none')
axes[0].set_title('Avg Sales by Day of Week', fontsize=14, fontweight='bold')
axes[0].set_ylabel('Avg Sales (₹ Ten Thousands)')
axes[0].tick_params(axis='x', rotation=30)
for sp in axes[0].spines.values(): sp.set_visible(False)

top_products = df.groupby('Product')['Sales'].sum().nlargest(10).reset_index()
axes[1].barh(top_products['Product'][::-1], top_products['Sales'][::-1]/1e5,
             color=COLORS[1], edgecolor='none')
axes[1].set_title('Top 10 Products by Revenue', fontsize=14, fontweight='bold')
axes[1].set_xlabel('Revenue (₹ Lakhs)')
for sp in axes[1].spines.values(): sp.set_visible(False)
fig.suptitle('📊 Sales Patterns Analysis', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{OUT}/05_sales_patterns.png', bbox_inches='tight', facecolor='#0f0f1a')
plt.close()
print("[OK] Viz 5: Sales Patterns")

# ── Summary Stats ─────────────────────────────────────────────────────────────
total_revenue = df['Sales'].sum()
total_profit  = df['Profit'].sum()
total_orders  = df['OrderID'].nunique()
avg_order_val = df['Sales'].mean()
top_category  = cat_perf.loc[cat_perf['Revenue'].idxmax(), 'Category']
top_region    = region_sales.loc[region_sales['Sales'].idxmax(), 'Region']

summary = {
    'project': 'Business Sales Analysis',
    'total_revenue_INR': round(total_revenue),
    'total_profit_INR': round(total_profit),
    'total_orders': int(total_orders),
    'avg_order_value_INR': round(avg_order_val, 2),
    'top_category': top_category,
    'top_region': top_region,
    'total_customers': df['CustomerID'].nunique(),
    'profit_margin_pct': round(total_profit/total_revenue*100, 2),
    'yoy_growth_pct': round(
        (df[df['Year']==2024]['Sales'].sum() - df[df['Year']==2023]['Sales'].sum())
        / df[df['Year']==2023]['Sales'].sum() * 100, 2),
}
with open(os.path.join(os.path.dirname(__file__), 'summary.json'), 'w') as f:
    json.dump(summary, f, indent=2)

print("\n" + "="*55)
print("   PROJECT 1: BUSINESS SALES ANALYSIS - SUMMARY")
print("="*55)
print(f"  Total Revenue      : Rs{total_revenue/1e7:.2f} Cr")
print(f"  Total Profit       : Rs{total_profit/1e7:.2f} Cr")
print(f"  Total Orders       : {total_orders:,}")
print(f"  Avg Order Value    : Rs{avg_order_val:,.0f}")
print(f"  Top Category       : {top_category}")
print(f"  Top Region         : {top_region}")
print(f"  Profit Margin      : {summary['profit_margin_pct']}%")
print(f"  YoY Growth         : {summary['yoy_growth_pct']}%")
print("="*55)
print(f"  [DONE] 5 visualizations saved to: {OUT}")
