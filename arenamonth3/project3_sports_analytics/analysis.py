"""
PROJECT 3: SPORTS ANALYTICS
=============================
Comprehensive cricket & football analytics:
- Player performance metrics
- Team win/loss statistics
- Match outcome prediction (ML)
- Form analysis & heatmaps
- Fantasy points modeling
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
import warnings, os, json
warnings.filterwarnings('ignore')

OUT = os.path.join(os.path.dirname(__file__), 'visualizations')
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({'figure.facecolor': '#0a0a0f', 'axes.facecolor': '#111120',
                     'axes.labelcolor': 'white', 'xtick.color': 'white',
                     'ytick.color': 'white', 'text.color': 'white',
                     'grid.color': '#222240', 'figure.dpi': 120})

COLORS = ['#ffd700','#00fa9a','#ff4500','#1e90ff','#ff69b4','#7fff00','#ff8c00']

# ── Generate Datasets ─────────────────────────────────────────────────────────
np.random.seed(21)
n_players = 200
teams = ['Mumbai Indians','Chennai Super Kings','Royal Challengers','Delhi Capitals',
         'Kolkata Knight Riders','Punjab Kings','Rajasthan Royals','Sunrisers']

# Cricket Player Stats
batting_avg = np.random.uniform(15, 65, n_players)
strike_rate = np.random.uniform(100, 200, n_players)
centuries   = np.random.poisson(3, n_players)
fifties     = np.random.poisson(8, n_players)
wickets     = np.random.poisson(15, n_players)
economy     = np.random.uniform(6, 12, n_players)
matches     = np.random.randint(20, 250, n_players)
fantasy_pts = (batting_avg*0.5 + strike_rate*0.2 + centuries*20 +
               fifties*10 - wickets*(-2) + np.random.normal(0,15,n_players))

players_df = pd.DataFrame({
    'PlayerID':   [f'P{i:03d}' for i in range(n_players)],
    'PlayerName': [f'Player_{i}' for i in range(n_players)],
    'Team':       np.random.choice(teams, n_players),
    'Role':       np.random.choice(['Batsman','Bowler','All-Rounder','Wicket-Keeper'],
                                   n_players, p=[0.40,0.35,0.20,0.05]),
    'Matches':    matches,
    'Runs':       np.round(batting_avg * matches * np.random.uniform(0.8,1.2,n_players)),
    'BattingAvg': np.round(batting_avg, 2),
    'StrikeRate': np.round(strike_rate, 2),
    'Centuries':  centuries,
    'Fifties':    fifties,
    'Wickets':    wickets,
    'Economy':    np.round(economy, 2),
    'FantasyPts': np.round(np.clip(fantasy_pts, 50, 500), 1),
})

# Match Data
n_matches = 500
match_df = pd.DataFrame({
    'MatchID':    range(n_matches),
    'Season':     np.random.choice([2020,2021,2022,2023,2024], n_matches),
    'Team1':      np.random.choice(teams, n_matches),
    'Team2':      np.random.choice(teams, n_matches),
    'Venue':      np.random.choice(['Wankhede','Eden Gardens','Chepauk','Chinnaswamy',
                                    'Feroz Shah Kotla','Narendra Modi Stadium'], n_matches),
    'Team1Score': np.random.randint(120, 230, n_matches),
    'Team2Score': np.random.randint(120, 230, n_matches),
    'Toss':       np.random.choice(['bat','field'], n_matches),
    'Pitch':      np.random.choice(['Batting','Bowling','Neutral'], n_matches),
})
match_df['Winner'] = np.where(match_df['Team1Score'] > match_df['Team2Score'],
                               match_df['Team1'], match_df['Team2'])
match_df['RunDiff'] = abs(match_df['Team1Score'] - match_df['Team2Score'])

players_df.to_csv(os.path.join(os.path.dirname(__file__), 'datasets', 'players.csv'), index=False)
match_df.to_csv(os.path.join(os.path.dirname(__file__), 'datasets', 'matches.csv'), index=False)
print(f" Sports datasets: {players_df.shape}, {match_df.shape}")

# ── VIZ 1: Top Batsmen ────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
top_bat = players_df.nlargest(10, 'BattingAvg')
bars = axes[0].barh(top_bat['PlayerName'][::-1], top_bat['BattingAvg'][::-1],
                    color=COLORS[0], edgecolor='none')
axes[0].set_title('Top 10 Batsmen by Batting Average', fontsize=14, fontweight='bold')
axes[0].set_xlabel('Batting Average')
for sp in axes[0].spines.values(): sp.set_visible(False)

axes[1].scatter(players_df['StrikeRate'], players_df['BattingAvg'],
                c=players_df['FantasyPts'], cmap='plasma', alpha=0.7, s=50, edgecolors='none')
axes[1].set_xlabel('Strike Rate'); axes[1].set_ylabel('Batting Average')
axes[1].set_title('Strike Rate vs Batting Average\n(Color = Fantasy Points)', fontsize=14, fontweight='bold')
for sp in axes[1].spines.values(): sp.set_visible(False)
fig.suptitle(' Batting Performance Analysis', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{OUT}/11_batting_performance.png', bbox_inches='tight', facecolor='#0a0a0f')
plt.close()
print(" Viz 11: Batting Performance")

# ── VIZ 2: Team Win Statistics ────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
win_counts = match_df['Winner'].value_counts()
axes[0].barh(win_counts.index, win_counts.values, color=COLORS[:len(win_counts)], edgecolor='none')
axes[0].set_title('Team Win Count (2020–2024)', fontsize=14, fontweight='bold')
axes[0].set_xlabel('Wins')
for sp in axes[0].spines.values(): sp.set_visible(False)

season_wins = match_df.groupby(['Season','Winner']).size().unstack(fill_value=0)
season_wins.plot(kind='bar', ax=axes[1], colormap='tab10', edgecolor='none', legend=True)
axes[1].set_title('Season-wise Win Distribution', fontsize=14, fontweight='bold')
axes[1].set_xlabel('Season'); axes[1].tick_params(axis='x', rotation=0)
axes[1].legend(fontsize=7, loc='upper right')
for sp in axes[1].spines.values(): sp.set_visible(False)
fig.suptitle(' Team Performance Statistics', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{OUT}/12_team_performance.png', bbox_inches='tight', facecolor='#0a0a0f')
plt.close()
print(" Viz 12: Team Performance")

# ── VIZ 3: Player Role Heatmap ────────────────────────────────────────────────
role_stats = players_df.groupby('Role').agg(
    AvgBattingAvg =('BattingAvg','mean'),
    AvgStrikeRate =('StrikeRate','mean'),
    AvgWickets    =('Wickets','mean'),
    AvgEconomy    =('Economy','mean'),
    AvgFantasyPts =('FantasyPts','mean')).round(2)

fig, ax = plt.subplots(figsize=(12, 5))
from sklearn.preprocessing import MinMaxScaler
role_scaled = pd.DataFrame(MinMaxScaler().fit_transform(role_stats),
                            index=role_stats.index, columns=role_stats.columns)
sns.heatmap(role_scaled, annot=role_stats, fmt='.1f', cmap='YlOrRd', ax=ax,
            linewidths=0.5, cbar_kws={'label':'Normalized Score'})
ax.set_title(' Player Role Performance Heatmap', fontsize=15, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{OUT}/13_role_heatmap.png', bbox_inches='tight', facecolor='#0a0a0f')
plt.close()
print(" Viz 13: Role Heatmap")

# ── VIZ 4: Score Distribution & Venue Analysis ───────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].hist(match_df['Team1Score'], bins=30, alpha=0.6, color=COLORS[0], label='Team1', edgecolor='none')
axes[0].hist(match_df['Team2Score'], bins=30, alpha=0.6, color=COLORS[1], label='Team2', edgecolor='none')
axes[0].axvline(match_df['Team1Score'].mean(), color=COLORS[0], ls='--', lw=1.5)
axes[0].axvline(match_df['Team2Score'].mean(), color=COLORS[1], ls='--', lw=1.5)
axes[0].set_title('Match Score Distribution', fontsize=14, fontweight='bold')
axes[0].set_xlabel('Score'); axes[0].legend()
for sp in axes[0].spines.values(): sp.set_visible(False)

venue_avg = match_df.groupby('Venue')[['Team1Score','Team2Score']].mean()
venue_avg.plot(kind='bar', ax=axes[1], color=[COLORS[3], COLORS[4]], edgecolor='none')
axes[1].set_title('Avg Scores by Venue', fontsize=14, fontweight='bold')
axes[1].set_xlabel(''); axes[1].tick_params(axis='x', rotation=45)
for sp in axes[1].spines.values(): sp.set_visible(False)
fig.suptitle(' Match Score Analysis', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{OUT}/14_score_analysis.png', bbox_inches='tight', facecolor='#0a0a0f')
plt.close()
print(" Viz 14: Score Analysis")

# ── VIZ 5: ML — Match Outcome Prediction ─────────────────────────────────────
match_df['HighScoring'] = (match_df[['Team1Score','Team2Score']].max(axis=1) > 175).astype(int)
feat = pd.get_dummies(match_df[['Team1Score','Team2Score','RunDiff','Toss','Pitch','Venue']])
X_tr, X_te, y_tr, y_te = train_test_split(feat, match_df['HighScoring'], test_size=0.2, random_state=42)
gb = GradientBoostingClassifier(n_estimators=100, random_state=42)
gb.fit(X_tr, y_tr)
fi = pd.Series(gb.feature_importances_, index=feat.columns).nlargest(10)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fi[::-1].plot(kind='barh', ax=axes[0], color=COLORS[2], edgecolor='none')
axes[0].set_title('ML: Feature Importance\n(High-Scoring Match Prediction)', fontsize=13, fontweight='bold')
axes[0].set_xlabel('Importance')
for sp in axes[0].spines.values(): sp.set_visible(False)

team_avg_score = pd.concat([
    match_df[['Team1','Team1Score']].rename(columns={'Team1':'Team','Team1Score':'Score'}),
    match_df[['Team2','Team2Score']].rename(columns={'Team2':'Team','Team2Score':'Score'})
]).groupby('Team')['Score'].agg(['mean','std'])
axes[1].barh(team_avg_score.index, team_avg_score['mean'],
             xerr=team_avg_score['std'], color=COLORS[0], edgecolor='none',
             capsize=4, error_kw=dict(ecolor='gray'))
axes[1].set_title('Team Avg Score ± Std Dev', fontsize=14, fontweight='bold')
axes[1].set_xlabel('Average Score')
for sp in axes[1].spines.values(): sp.set_visible(False)
fig.suptitle(' Predictive Sports Analytics', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{OUT}/15_predictive_sports.png', bbox_inches='tight', facecolor='#0a0a0f')
plt.close()
print(" Viz 15: Predictive Sports Analytics")

summary = {
    'project': 'Sports Analytics',
    'total_players': n_players,
    'total_matches': n_matches,
    'top_batsman_avg': round(players_df['BattingAvg'].max(), 2),
    'highest_team_wins': win_counts.idxmax(),
    'most_wins': int(win_counts.max()),
    'avg_match_score': round(match_df[['Team1Score','Team2Score']].values.mean(), 1),
    'ml_accuracy_pct': round(gb.score(X_te, y_te)*100, 2),
    'top_fantasy_player': players_df.loc[players_df['FantasyPts'].idxmax(), 'PlayerName'],
}
with open(os.path.join(os.path.dirname(__file__), 'summary.json'), 'w') as f:
    json.dump(summary, f, indent=2)

print("\n" + "="*55)
print("   PROJECT 3: SPORTS ANALYTICS - SUMMARY")
print("="*55)
for k, v in summary.items():
    print(f"  {k:<35}: {v}")
print(f" 5 visualizations saved to: {OUT}")
