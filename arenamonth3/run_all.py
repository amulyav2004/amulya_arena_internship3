"""
Master runner: executes all 5 analysis projects and generates summary JSON
"""
import subprocess, sys, os, json

os.chdir(os.path.dirname(os.path.abspath(__file__)))

env = os.environ.copy()
env['PYTHONIOENCODING'] = 'utf-8'

projects = [
    ('project1_sales_analysis',    'analysis.py', 'Project 1: Business Sales Analysis'),
    ('project2_healthcare_analysis','analysis.py', 'Project 2: Healthcare Data Analysis'),
    ('project3_sports_analytics',   'analysis.py', 'Project 3: Sports Analytics'),
    ('project4_financial_analysis', 'analysis.py', 'Project 4: Financial Market Analysis'),
    ('project5_ecommerce_analytics','analysis.py', 'Project 5: E-Commerce Analytics'),
]

results = {}
for folder, script, name in projects:
    print(f"\n{'='*60}")
    print(f"  Running {name}")
    print(f"{'='*60}")
    path = os.path.join(folder, script)
    proc = subprocess.run(
        [sys.executable, path],
        capture_output=True, text=True, encoding='utf-8', errors='replace',
        cwd=os.path.dirname(os.path.abspath(__file__)),
        env=env
    )
    output = proc.stdout + proc.stderr
    for line in output.split('\n'):
        if line.strip():
            print(line)
    results[folder] = 'OK' if proc.returncode == 0 else f'ERROR (code {proc.returncode})'

print("\n" + "="*60)
print("  ALL PROJECTS STATUS")
print("="*60)
for k, v in results.items():
    print(f"  {k:<40}: {v}")

# Load all summaries
all_summaries = {}
for folder, _, _ in projects:
    sfile = os.path.join(folder, 'summary.json')
    if os.path.exists(sfile):
        with open(sfile) as f:
            all_summaries[folder] = json.load(f)

with open('portfolio_summary.json', 'w') as f:
    json.dump(all_summaries, f, indent=2)

print("\n[DONE] portfolio_summary.json written.")
print("[DONE] All projects complete!")
