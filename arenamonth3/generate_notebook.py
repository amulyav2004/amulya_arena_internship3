import json
import os
import nbformat as nbf

def create_notebook():
    nb = nbf.v4.new_notebook()
    
    with open('portfolio_summary.json') as f:
        data = json.load(f)
    
    cells = []
    
    # Title
    cells.append(nbf.v4.new_markdown_cell("""# Data Analysis Portfolio - Executive Summary
This notebook contains an interactive summary of 5 full-scale data analysis projects covering diverse domains:
- **Business Sales & Operations**
- **Healthcare & Hospital Management**
- **Sports Analytics**
- **Financial Market Strategies**
- **E-Commerce Conversion & Churn**
"""))
    
    for folder, summary in data.items():
        name = summary.get('project', folder.replace('_', ' ').title())
        cells.append(nbf.v4.new_markdown_cell(f"## {name}"))
        
        table = "| Metric | Value |\n|---|---|\n"
        for k, v in summary.items():
            if k == 'project' or isinstance(v, dict): continue
            table += f"| **{k.replace('_', ' ').title()}** | {v} |\n"
        
        if 'annual_returns' in summary:
            table += "\n### Annual Returns\n| Stock | Return % |\n|---|---|\n"
            for s, r in summary['annual_returns'].items():
                 table += f"| {s} | {r}% |\n"
        
        cells.append(nbf.v4.new_markdown_cell(table))
        
        # Load one image as example
        img_code = nbf.v4.new_markdown_cell(f"*(Visualizations available in `{folder}/visualizations/`)*")
        cells.append(img_code)
    
    nb['cells'] = cells
    with open('portfolio_summary.ipynb', 'w') as f:
        nbf.write(nb, f)

if __name__ == '__main__':
    create_notebook()
    print("[OK] portfolio_summary.ipynb created")
