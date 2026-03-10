"""
PROJECT 2: HEALTHCARE DATA ANALYSIS
=====================================
Comprehensive hospital & patient analytics:
- Patient demographics & admission patterns
- Treatment cost analysis by department
- Readmission risk profiling
- Satisfaction scores
- Staff efficiency metrics
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import warnings, os, json
warnings.filterwarnings('ignore')

OUT = os.path.join(os.path.dirname(__file__), 'visualizations')
os.makedirs(OUT, exist_ok=True)

sns.set_theme(style='darkgrid')
plt.rcParams.update({'figure.facecolor': '#0f0f1a', 'axes.facecolor': '#0d1b2a',
                     'axes.labelcolor': 'white', 'xtick.color': 'white',
                     'ytick.color': 'white', 'text.color': 'white',
                     'grid.color': '#1e3a5f', 'figure.dpi': 120})

COLORS = ['#00d4ff','#ff6b9d','#c8ff57','#ffa62b','#a78bfa','#34d399','#f87171']

# ── Generate Dataset ──────────────────────────────────────────────────────────
np.random.seed(7)
n = 3000
departments = ['Cardiology','Pediatrics','Orthopedics','Neurology',
                'Oncology','General','Emergency']
blood_groups= ['A+','A-','B+','B-','O+','O-','AB+','AB-']
diagnoses   = ['Hypertension','Fracture','Diabetes','Appendicitis',
                'Pneumonia','Migraine','Cancer','Gastroenteritis']

age  = np.random.randint(1, 90, n)
dept = np.random.choice(departments, n, p=[0.20,0.15,0.15,0.12,0.10,0.18,0.10])
los  = np.random.randint(1, 21, n)   # Length of stay
base_cost = {'Cardiology':85000,'Pediatrics':35000,'Orthopedics':72000,
             'Neurology':68000,'Oncology':150000,'General':25000,'Emergency':45000}
cost = [base_cost[d]*(0.6+np.random.random()*0.8)*(los[i]/7) for i,d in enumerate(dept)]
satisfaction = np.clip(np.random.normal(4.0, 0.7, n), 1, 5)
readmitted   = ((np.array(los) > 10) | (np.array(age) > 65) |
                (np.random.random(n) < 0.08)).astype(int)

df = pd.DataFrame({
    'PatientID':    [f'PAT{i:05d}' for i in range(n)],
    'Age':          age,
    'Gender':       np.random.choice(['Male','Female'], n),
    'BloodGroup':   np.random.choice(blood_groups, n),
    'Department':   dept,
    'Diagnosis':    np.random.choice(diagnoses, n),
    'LengthOfStay': los,
    'TreatmentCost':np.round(cost, 0),
    'Satisfaction': np.round(satisfaction, 1),
    'Readmitted':   readmitted,
    'AdmissionType':np.random.choice(['Emergency','Elective','Urgent'], n, p=[0.4,0.4,0.2]),
    'StaffRating':  np.round(np.random.uniform(3.0, 5.0, n), 1),
    'Month':        np.random.choice(range(1,13), n),
})
df.to_csv(os.path.join(os.path.dirname(__file__), 'datasets', 'healthcare_data.csv'), index=False)
print(f" Healthcare dataset created: {df.shape}")

# ── VIZ 1: Age Distribution by Department ────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
for i, dept_name in enumerate(departments[:4]):
    d = df[df['Department']==dept_name]['Age']
    axes[0].hist(d, bins=20, alpha=0.6, label=dept_name, color=COLORS[i])
axes[0].set_title('Age Distribution by Department', fontsize=14, fontweight='bold')
axes[0].set_xlabel('Age'); axes[0].set_ylabel('Count')
axes[0].legend(fontsize=8)
for sp in axes[0].spines.values(): sp.set_visible(False)

dept_cost = df.groupby('Department')['TreatmentCost'].mean().sort_values(ascending=True)
axes[1].barh(dept_cost.index, dept_cost.values/1000, color=COLORS[:len(dept_cost)], edgecolor='none')
axes[1].set_title('Avg Treatment Cost by Department', fontsize=14, fontweight='bold')
axes[1].set_xlabel('Cost (₹ Thousands)')
for sp in axes[1].spines.values(): sp.set_visible(False)
fig.suptitle(' Patient Demographics & Cost Analysis', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{OUT}/06_patient_demographics.png', bbox_inches='tight', facecolor='#0f0f1a')
plt.close()
print(" Viz 6: Patient Demographics")

# ── VIZ 2: Satisfaction Heatmap ───────────────────────────────────────────────
pivot_sat = df.pivot_table(values='Satisfaction', index='Department',
                            columns='AdmissionType', aggfunc='mean')
fig, ax = plt.subplots(figsize=(10, 6))
sns.heatmap(pivot_sat, annot=True, fmt='.2f', cmap='RdYlGn', ax=ax,
            vmin=1, vmax=5, linewidths=0.5, cbar_kws={'label':'Satisfaction Score'})
ax.set_title(' Patient Satisfaction: Department x Admission Type', fontsize=15, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{OUT}/07_satisfaction_heatmap.png', bbox_inches='tight', facecolor='#0f0f1a')
plt.close()
print(" Viz 7: Satisfaction Heatmap")

# ── VIZ 3: Readmission Analysis ───────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
readm_rate = df.groupby('Department')['Readmitted'].mean()*100
bars = axes[0].bar(readm_rate.index, readm_rate.values,
                   color=[COLORS[0] if v < 20 else COLORS[1] for v in readm_rate.values],
                   edgecolor='none')
axes[0].axhline(readm_rate.mean(), color='yellow', linestyle='--', lw=1.5, label=f'Avg: {readm_rate.mean():.1f}%')
axes[0].set_title('Readmission Rate by Department', fontsize=14, fontweight='bold')
axes[0].set_ylabel('Readmission Rate (%)') ; axes[0].legend()
axes[0].tick_params(axis='x', rotation=45)
for sp in axes[0].spines.values(): sp.set_visible(False)

age_bins = pd.cut(df['Age'], bins=[0,18,35,50,65,100], labels=['0-18','19-35','36-50','51-65','65+'])
readm_by_age = df.groupby(age_bins, observed=True)['Readmitted'].mean()*100
axes[1].bar(readm_by_age.index.astype(str), readm_by_age.values, color=COLORS[2], edgecolor='none')
axes[1].set_title('Readmission Rate by Age Group', fontsize=14, fontweight='bold')
axes[1].set_ylabel('Readmission Rate (%)') ; axes[1].set_xlabel('Age Group')
for sp in axes[1].spines.values(): sp.set_visible(False)
fig.suptitle(' Readmission Risk Analysis', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{OUT}/08_readmission_analysis.png', bbox_inches='tight', facecolor='#0f0f1a')
plt.close()
print(" Viz 8: Readmission Analysis")

# ── VIZ 4: Monthly Admissions ─────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
monthly = df.groupby('Month').size().reset_index(name='Admissions')
axes[0].plot(monthly['Month'], monthly['Admissions'], color=COLORS[0], lw=2.5, marker='o')
axes[0].fill_between(monthly['Month'], monthly['Admissions'], alpha=0.2, color=COLORS[0])
axes[0].set_xticks(range(1,13))
axes[0].set_xticklabels(['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'], rotation=45)
axes[0].set_title('Monthly Hospital Admissions', fontsize=14, fontweight='bold')
axes[0].set_ylabel('Admissions')
for sp in axes[0].spines.values(): sp.set_visible(False)

gender_dept = df.pivot_table(values='PatientID', index='Department', columns='Gender', aggfunc='count')
gender_dept.plot(kind='bar', ax=axes[1], color=[COLORS[0], COLORS[1]], edgecolor='none')
axes[1].set_title('Admissions by Department & Gender', fontsize=14, fontweight='bold')
axes[1].set_xlabel(''); axes[1].legend(title='Gender')
axes[1].tick_params(axis='x', rotation=45)
for sp in axes[1].spines.values(): sp.set_visible(False)
fig.suptitle(' Admission Patterns', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{OUT}/09_admission_patterns.png', bbox_inches='tight', facecolor='#0f0f1a')
plt.close()
print(" Viz 9: Admission Patterns")

# ── VIZ 5: ML — Readmission Prediction Feature Importance ────────────────────
features = pd.get_dummies(df[['Age','LengthOfStay','TreatmentCost','Satisfaction',
                               'StaffRating','Department','AdmissionType','Gender']])
X_train, X_test, y_train, y_test = train_test_split(
    features, df['Readmitted'], test_size=0.2, random_state=42)
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
fi = pd.Series(rf.feature_importances_, index=features.columns).nlargest(10)
fig, ax = plt.subplots(figsize=(12, 6))
fi[::-1].plot(kind='barh', ax=ax, color=COLORS[3], edgecolor='none')
ax.set_title(' ML Feature Importance: Readmission Prediction', fontsize=15, fontweight='bold')
ax.set_xlabel('Importance Score')
for sp in ax.spines.values(): sp.set_visible(False)
plt.tight_layout()
plt.savefig(f'{OUT}/10_ml_readmission_prediction.png', bbox_inches='tight', facecolor='#0f0f1a')
plt.close()
print(" Viz 10: ML Readmission Prediction")

# ── Summary ───────────────────────────────────────────────────────────────────
summary = {
    'project': 'Healthcare Data Analysis',
    'total_patients': n,
    'avg_treatment_cost_INR': round(df['TreatmentCost'].mean()),
    'avg_satisfaction': round(df['Satisfaction'].mean(), 2),
    'overall_readmission_rate_pct': round(df['Readmitted'].mean()*100, 2),
    'avg_length_of_stay_days': round(df['LengthOfStay'].mean(), 1),
    'top_dept_by_cost': df.groupby('Department')['TreatmentCost'].mean().idxmax(),
    'best_satisfaction_dept': df.groupby('Department')['Satisfaction'].mean().idxmax(),
    'ml_accuracy_pct': round(rf.score(X_test, y_test)*100, 2),
}
with open(os.path.join(os.path.dirname(__file__), 'summary.json'), 'w') as f:
    json.dump(summary, f, indent=2)

print("\n" + "="*55)
print("   PROJECT 2: HEALTHCARE ANALYSIS - SUMMARY")
print("="*55)
for k, v in summary.items():
    print(f"  {k:<35}: {v}")
print(f"   5 visualizations saved to: {OUT}")
