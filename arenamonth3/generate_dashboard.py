import json
import os

def generate_html():
    with open('portfolio_summary.json') as f:
        data = json.load(f)
    
    html = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Data Analysis Portfolio</title>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&family=Outfit:wght@400;700&display=swap" rel="stylesheet">
    <style>
        :root {
            --bg: #0f172a;
            --card-bg: #1e293b;
            --accent: #38bdf8;
            --text-primary: #f8fafc;
            --text-secondary: #94a3b8;
            --success: #22c55e;
        }

        body {
            font-family: 'Inter', sans-serif;
            background-color: var(--bg);
            color: var(--text-primary);
            margin: 0;
            padding: 0;
            line-height: 1.6;
        }

        header {
            padding: 4rem 2rem;
            text-align: center;
            background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
            border-bottom: 1px solid #334155;
        }

        header h1 {
            font-family: 'Outfit', sans-serif;
            font-size: 3.5rem;
            margin: 0;
            background: linear-gradient(to right, #38bdf8, #818cf8);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }

        header p {
            color: var(--text-secondary);
            font-size: 1.2rem;
            max-width: 800px;
            margin: 1rem auto;
        }

        .container {
            max-width: 1200px;
            margin: 0 auto;
            padding: 2rem;
        }

        .project-grid {
            display: grid;
            grid-template-columns: 1fr;
            gap: 3rem;
            margin-top: 2rem;
        }

        .project-card {
            background-color: var(--card-bg);
            border-radius: 1.5rem;
            padding: 2.5rem;
            border: 1px solid #334155;
            transition: transform 0.3s ease, box-shadow 0.3s ease;
        }

        .project-card:hover {
            transform: translateY(-5px);
            box-shadow: 0 20px 25px -5px rgba(0, 0, 0, 0.1), 0 10px 10px -5px rgba(0, 0, 0, 0.04);
        }

        .project-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 2rem;
            border-bottom: 1px solid #334155;
            padding-bottom: 1rem;
        }

        .project-header h2 {
            font-family: 'Outfit', sans-serif;
            font-size: 2rem;
            margin: 0;
            color: var(--accent);
        }

        .stats-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 1.5rem;
            margin-bottom: 2rem;
        }

        .stat-item {
            background: #0f172a;
            padding: 1.5rem;
            border-radius: 1rem;
            text-align: center;
            border: 1px solid #334155;
        }

        .stat-value {
            display: block;
            font-size: 1.5rem;
            font-weight: 700;
            color: var(--text-primary);
        }

        .stat-label {
            display: block;
            font-size: 0.8rem;
            color: var(--text-secondary);
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-top: 0.5rem;
        }

        .viz-gallery {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(350px, 1fr));
            gap: 1.5rem;
            margin-top: 2rem;
        }

        .viz-item {
            border-radius: 1rem;
            overflow: hidden;
            border: 1px solid #334155;
            background: #0f172a;
        }

        .viz-item img {
            width: 100%;
            display: block;
            transition: transform 0.5s ease;
        }

        .viz-item:hover img {
            transform: scale(1.05);
        }

        footer {
            text-align: center;
            padding: 4rem 2rem;
            color: var(--text-secondary);
            font-size: 0.9rem;
        }

        @media (max-width: 768px) {
            header h1 { font-size: 2.5rem; }
            .container { padding: 1rem; }
            .project-card { padding: 1.5rem; }
        }
    </style>
</head>
<body>

<header>
    <h1>Data Analysis Portfolio</h1>
    <p>A professional showcase of 5+ end-to-end data analysis projects utilizing Python, Pandas, Matplotlib, Seaborn, and Machine Learning.</p>
</header>

<div class="container">
    <div class="project-grid">
"""

    for folder, summary in data.items():
        name = summary.get('project', folder.replace('_', ' ').title())
        html += f"""
        <div class="project-card">
            <div class="project-header">
                <h2>{name}</h2>
            </div>
            
            <div class="stats-grid">
"""
        # Add stats
        for k, v in summary.items():
            if k == 'project' or isinstance(v, dict): continue
            label = k.replace('_', ' ').title()
            val = v
            if 'INR' in k:
                if v > 10000000: val = f"Rs {v/10000000:.2f} Cr"
                elif v > 100000: val = f"Rs {v/1000:.1f}K"
                else: val = f"Rs {v}"
            
            html += f"""
                <div class="stat-item">
                    <span class="stat-value">{val}</span>
                    <span class="stat-label">{label}</span>
                </div>
"""
        html += """
            </div>
            
            <div class="viz-gallery">
"""
        # Find visualizations
        viz_path = os.path.join(folder, 'visualizations')
        if os.path.exists(viz_path):
            images = [f for f in os.listdir(viz_path) if f.endswith('.png')]
            for img in images:
                # Use relative paths for the dashboard
                rel_img_path = f"../{folder}/visualizations/{img}"
                html += f"""
                <div class="viz-item">
                    <img src="{rel_img_path}" alt="{img}" loading="lazy">
                </div>
"""
        
        html += """
            </div>
        </div>
"""

    html += """
    </div>
</div>

<footer>
    <p>&copy; 2026 Data Analysis Portfolio. Built with Python & Love.</p>
</footer>

</body>
</html>
"""
    
    with open('portfolio_dashboard/index.html', 'w', encoding='utf-8') as f:
        f.write(html)

if __name__ == '__main__':
    generate_html()
    print("[OK] portfolio_dashboard/index.html created")
