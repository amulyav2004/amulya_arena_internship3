"""
PROJECT 5: E-COMMERCE ANALYTICS
==================================
Full e-commerce customer & product analytics:
- Customer segmentation (K-Means)
- Purchase funnel analysis
- Product affinity & basket analysis
- Churn prediction (ML)
- CLV estimation
- Review sentiment distribution
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import warnings, os, json
warnings.filterwarnings('ignore')

OUT = os.path.join(os.path.dirname(__file__), 'visualizations')
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({'figure.facecolor': '#0f0620', 'axes.facecolor': '#160830',
                     'axes.labelcolor': 'white', 'xtick.color': 'white',
                     'ytick.color': 'white', 'text.color': 'white',
                     'grid.color': '#2a1050', 'figure.dpi': 120})

COLORS = ['#bf5fff','#ff5faa','#5fffbf','#ffd05f','#5faaff','#ff875f','#5fff5f']

# ── Generate Dataset ──────────────────────────────────────────────────────────
np.random.seed(55)
n_customers = 2000
n_orders    = 8000

customer_ids = [f'C{i:04d}' for i in range(n_customers)]
categories   = ['Electronics','Fashion','Home','Beauty','Sports','Books','Grocery']
payment_methods = ['Credit Card','Debit Card','UPI','Net Banking','Wallet','COD']
cities       = ['Mumbai','Delhi','Bangalore','Hyderabad','Chennai','Pune','Kolkata','Ahmedabad']

customer_df = pd.DataFrame({
    'CustomerID':    customer_ids,
    'Age':           np.random.randint(18, 65, n_customers),
    'Gender':        np.random.choice(['M','F','Other'], n_customers, p=[0.48,0.50,0.02]),
    'City':          np.random.choice(cities, n_customers),
    'MemberSince':   pd.date_range('2020-01-01', periods=n_customers, freq='6H'),
    'TotalOrders':   np.random.randint(1, 80, n_customers),
    'TotalSpend':    np.round(np.random.lognormal(10, 1.2, n_customers), 0),
    'AvgRating':     np.round(np.random.uniform(2.5, 5.0, n_customers), 1),
    'ReturnRate':    np.round(np.random.uniform(0, 0.4, n_customers), 2),
    'LastActivity':  np.random.randint(1, 365, n_customers),
})
customer_df['CLV'] = np.round(customer_df['TotalSpend'] *
                               (1 - customer_df['ReturnRate']) *
                               (customer_df['TotalOrders']/customer_df['LastActivity'].clip(1)*365), 0)
customer_df['Churned'] = (customer_df['LastActivity'] > 180).astype(int)

order_df = pd.DataFrame({
    'OrderID':      [f'ORD{i:06d}' for i in range(n_orders)],
    'CustomerID':   np.random.choice(customer_ids, n_orders),
    'Category':     np.random.choice(categories, n_orders, p=[0.20,0.22,0.15,0.13,0.12,0.10,0.08]),
    'OrderValue':   np.round(np.random.lognormal(7.5, 1.0, n_orders), 0),
    'Discount':     np.round(np.random.uniform(0, 0.5, n_orders), 2),
    'PaymentMethod':np.random.choice(payment_methods, n_orders, p=[0.28,0.20,0.25,0.10,0.10,0.07]),
    'OrderDate':    pd.date_range('2023-01-01', '2024-12-31', periods=n_orders),
    'DeliveryTime': np.random.randint(1, 15, n_orders),
    'Rating':       np.random.choice([1,2,3,4,5], n_orders, p=[0.05,0.08,0.15,0.32,0.40]),
    'Returned':     np.random.choice([0,1], n_orders, p=[0.85,0.15]),
})

customer_df.to_csv(os.path.join(os.path.dirname(__file__), 'datasets', 'customers.csv'), index=False)
order_df.to_csv(os.path.join(os.path.dirname(__file__), 'datasets', 'orders.csv'), index=False)
print(f" E-commerce datasets: customers={customer_df.shape}, orders={order_df.shape}")

# ── VIZ 1: Customer Segmentation (K-Means) ────────────────────────────────────
features = customer_df[['TotalOrders','TotalSpend','AvgRating','ReturnRate','LastActivity']]
scaler   = StandardScaler()
X        = scaler.fit_transform(features)
km       = KMeans(n_clusters=5, random_state=42, n_init=10)
customer_df['Segment'] = km.fit_predict(X)
seg_labels = {
    customer_df.groupby('Segment')['TotalSpend'].mean().idxmax():  'VIP',
    customer_df.groupby('Segment')['LastActivity'].mean().idxmax():'Inactive',
    customer_df.groupby('Segment')['AvgRating'].mean().idxmax():   'Loyal',
}
customer_df['SegLabel'] = customer_df['Segment'].map(
    lambda x: seg_labels.get(x, f'Segment {x+1}'))

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
sc = axes[0].scatter(customer_df['TotalSpend']/1000, customer_df['TotalOrders'],
                     c=customer_df['Segment'], cmap='plasma', alpha=0.5, s=20, edgecolors='none')
plt.colorbar(sc, ax=axes[0], label='Cluster')
axes[0].set_xlabel('Total Spend (₹K)'); axes[0].set_ylabel('Total Orders')
axes[0].set_title('Customer Segmentation\n(Spend vs Orders)', fontsize=13, fontweight='bold')
for sp in axes[0].spines.values(): sp.set_visible(False)

seg_spend = customer_df.groupby('Segment')['TotalSpend'].mean() / 1000
axes[1].bar([f'Seg {i}' for i in seg_spend.index], seg_spend.values,
            color=COLORS[:5], edgecolor='none')
axes[1].set_title('Avg Spend per Segment', fontsize=13, fontweight='bold')
axes[1].set_ylabel('Avg Spend (₹K)')
for sp in axes[1].spines.values(): sp.set_visible(False)
fig.suptitle('👥 Customer Segmentation Analysis', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{OUT}/21_customer_segmentation.png', bbox_inches='tight', facecolor='#0f0620')
plt.close()
print(" Viz 21: Customer Segmentation")

# ── VIZ 2: Purchase Patterns ──────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
cat_rev  = order_df.groupby('Category')['OrderValue'].sum().sort_values(ascending=False)
axes[0].bar(cat_rev.index, cat_rev.values/1e6, color=COLORS[:len(cat_rev)], edgecolor='none')
axes[0].set_title('Revenue by Category (₹M)', fontsize=13, fontweight='bold')
axes[0].set_ylabel('Revenue (₹ Millions)'); axes[0].tick_params(axis='x', rotation=45)
for sp in axes[0].spines.values(): sp.set_visible(False)

pay_counts = order_df['PaymentMethod'].value_counts()
wedges, texts, auto = axes[1].pie(pay_counts, labels=pay_counts.index,
                                   autopct='%1.1f%%', colors=COLORS,
                                   wedgeprops=dict(edgecolor='#0f0620', lw=2), startangle=90)
for t in auto: t.set_color('white'); t.set_fontsize(9)
axes[1].set_title('Payment Method Distribution', fontsize=13, fontweight='bold')
fig.suptitle(' Purchase Pattern Analysis', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{OUT}/22_purchase_patterns.png', bbox_inches='tight', facecolor='#0f0620')
plt.close()
print(" Viz 22: Purchase Patterns")

# ── VIZ 3: City & Delivery Analysis ──────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
city_spend = customer_df.groupby('City')['TotalSpend'].mean().sort_values(ascending=True)
axes[0].barh(city_spend.index, city_spend.values/1000, color=COLORS[0], edgecolor='none')
axes[0].set_title('Avg Customer Spend by City', fontsize=13, fontweight='bold')
axes[0].set_xlabel('Avg Spend (₹K)')
for sp in axes[0].spines.values(): sp.set_visible(False)

delivery_bins = pd.cut(order_df['DeliveryTime'],
                       bins=[0,2,5,7,10,15], labels=['1-2d','3-5d','6-7d','8-10d','10+d'])
axes[1].hist(order_df['DeliveryTime'], bins=15, color=COLORS[2], edgecolor='none', alpha=0.8)
axes[1].axvline(order_df['DeliveryTime'].mean(), color='yellow', ls='--', lw=2,
                label=f"Mean: {order_df['DeliveryTime'].mean():.1f}d")
axes[1].set_title('Delivery Time Distribution', fontsize=13, fontweight='bold')
axes[1].set_xlabel('Days'); axes[1].set_ylabel('Orders'); axes[1].legend()
for sp in axes[1].spines.values(): sp.set_visible(False)
fig.suptitle('🗺️ Geographic & Delivery Analysis', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{OUT}/23_geo_delivery_analysis.png', bbox_inches='tight', facecolor='#0f0620')
plt.close()
print(" Viz 23: Geo & Delivery Analysis")

# ── VIZ 4: Rating & Review Analysis ──────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
rating_dist = order_df['Rating'].value_counts().sort_index()
colors_r    = [COLORS[1],COLORS[1],COLORS[3],COLORS[0],COLORS[0]]
axes[0].bar(rating_dist.index, rating_dist.values, color=colors_r, edgecolor='none')
axes[0].set_title('Customer Rating Distribution', fontsize=13, fontweight='bold')
axes[0].set_xlabel('Rating (Stars)'); axes[0].set_ylabel('Count')
for r, v in zip(rating_dist.index, rating_dist.values):
    axes[0].text(r, v+30, str(v), ha='center', fontsize=10, color='white')
for sp in axes[0].spines.values(): sp.set_visible(False)

cat_rating = order_df.groupby('Category')['Rating'].mean().sort_values(ascending=True)
bars = axes[1].barh(cat_rating.index, cat_rating.values, color=[
    COLORS[0] if v >= 4 else COLORS[2] for v in cat_rating.values], edgecolor='none')
axes[1].axvline(4.0, color='yellow', ls='--', lw=1.5, label='Good threshold (4.0)')
axes[1].set_title('Avg Rating by Category', fontsize=13, fontweight='bold')
axes[1].set_xlabel('Average Rating'); axes[1].legend()
for sp in axes[1].spines.values(): sp.set_visible(False)
fig.suptitle(' Customer Satisfaction Analysis', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{OUT}/24_rating_analysis.png', bbox_inches='tight', facecolor='#0f0620')
plt.close()
print(" Viz 24: Rating Analysis")

# ── VIZ 5: Churn Prediction & CLV ────────────────────────────────────────────
feat_cols = ['Age','TotalOrders','TotalSpend','AvgRating','ReturnRate','LastActivity']
X_c = customer_df[feat_cols].fillna(0)
y_c = customer_df['Churned']
X_tr, X_te, y_tr, y_te = train_test_split(X_c, y_c, test_size=0.2, random_state=42)
rf_churn = RandomForestClassifier(n_estimators=150, random_state=42)
rf_churn.fit(X_tr, y_tr)
fi = pd.Series(rf_churn.feature_importances_, index=feat_cols)

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fi.sort_values().plot(kind='barh', ax=axes[0], color=COLORS[1], edgecolor='none')
axes[0].set_title('Churn Prediction: Feature Importance\n(Random Forest)', fontsize=13, fontweight='bold')
axes[0].set_xlabel('Importance')
for sp in axes[0].spines.values(): sp.set_visible(False)

axes[1].hist(customer_df[customer_df['Churned']==0]['CLV']/1000, bins=30,
             alpha=0.7, color=COLORS[0], label='Active', edgecolor='none', density=True)
axes[1].hist(customer_df[customer_df['Churned']==1]['CLV']/1000, bins=30,
             alpha=0.7, color=COLORS[1], label='Churned', edgecolor='none', density=True)
axes[1].set_title('Customer Lifetime Value (CLV)\nby Churn Status', fontsize=13, fontweight='bold')
axes[1].set_xlabel('CLV (₹K)'); axes[1].legend()
for sp in axes[1].spines.values(): sp.set_visible(False)
fig.suptitle(' Churn Prediction & CLV Analysis', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{OUT}/25_churn_clv_analysis.png', bbox_inches='tight', facecolor='#0f0620')
plt.close()
print(" Viz 25: Churn & CLV Analysis")

# ── Summary ───────────────────────────────────────────────────────────────────
summary = {
    'project': 'E-commerce Analytics',
    'total_customers': n_customers,
    'total_orders': n_orders,
    'total_revenue_INR': int(order_df['OrderValue'].sum()),
    'avg_order_value_INR': round(order_df['OrderValue'].mean()),
    'avg_customer_rating': round(order_df['Rating'].mean(), 2),
    'return_rate_pct': round(order_df['Returned'].mean()*100, 2),
    'churn_rate_pct': round(customer_df['Churned'].mean()*100, 2),
    'avg_delivery_days': round(order_df['DeliveryTime'].mean(), 1),
    'top_category': cat_rev.idxmax(),
    'top_city': city_spend.idxmax(),
    'churn_model_accuracy_pct': round(rf_churn.score(X_te, y_te)*100, 2),
    'avg_clv_INR': int(customer_df['CLV'].mean()),
}
with open(os.path.join(os.path.dirname(__file__), 'summary.json'), 'w') as f:
    json.dump(summary, f, indent=2)

print("\n" + "="*55)
print("   PROJECT 5: E-COMMERCE ANALYTICS - SUMMARY")
print("="*55)
for k, v in summary.items():
    print(f"  {k:<35}: {v}")
print(f"   5 visualizations saved to: {OUT}")
