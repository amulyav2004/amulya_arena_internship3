from fpdf import FPDF
import os

class DocumentationReport(FPDF):
    def header(self):
        self.set_fill_color(30, 41, 59)
        self.rect(0, 0, 210, 30, 'F')
        self.set_font('helvetica', 'B', 22)
        self.set_text_color(255, 255, 255)
        self.cell(0, 20, 'Data Analysis Portfolio - Documentation', 0, 1, 'C')
        self.ln(10)

    def footer(self):
        self.set_y(-15)
        self.set_font('helvetica', 'I', 8)
        self.set_text_color(128)
        self.cell(0, 10, f'Page {self.page_no()}', 0, 0, 'C')
        
    def chapter_title(self, title):
        self.set_font('helvetica', 'B', 16)
        self.set_fill_color(241, 245, 249)
        self.set_text_color(15, 23, 42)
        self.cell(0, 10, f' {title}', 0, 1, 'L', fill=True)
        self.ln(5)
        
    def chapter_body(self, text):
        self.set_font('helvetica', '', 11)
        self.set_text_color(51, 65, 85)
        self.multi_cell(0, 6, text)
        self.ln(8)

def create_doc():
    pdf = DocumentationReport()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    # 1. Project overview and objectives
    pdf.chapter_title('1. Project Overview and Objectives')
    overview = (
        "Project Overview: This Data Analysis Portfolio is a comprehensive collection of 5 end-to-end "
        "data analysis projects covering Business Sales, Healthcare, Sports, Financial Markets, and E-commerce.\n\n"
        "Objectives:\n"
        "- Demonstrate advanced pandas manipulation on large synthetic datasets (5.2M+ records).\n"
        "- Generate over 25 unique visualizations using matplotlib and seaborn.\n"
        "- Apply statistical modeling and basic machine learning through scikit-learn.\n"
        "- Distill raw data into actionable business and domain-specific insights.\n"
        "- Present findings via an interactive dashboard, professional PDF reports, and Jupyter Notebooks."
    )
    pdf.chapter_body(overview)

    # 2. Setup and installation instructions
    pdf.chapter_title('2. Setup and Installation Instructions')
    setup = (
        "Prerequisites: Python 3.10+ installed on your system.\n\n"
        "1. Clone the repository to your local machine.\n"
        "2. Create a virtual environment (optional but recommended):\n"
        "   python -m venv venv\n"
        "   source venv/bin/activate  (or venv\\Scripts\\activate on Windows)\n"
        "3. Install the required dependencies (pip install -r requirements.txt):\n"
        "   - pandas, numpy, matplotlib, seaborn, scikit-learn, fpdf, nbformat\n"
        "4. Generating reports & notebooks: run `python create_missing_files.py` to compile uncompiled notes.\n"
        "5. Running the Dashboard: Open `portfolio_dashboard/index.html` in any modern web browser to view the interactive HTML dashboard."
    )
    pdf.chapter_body(setup)

    # 3. Code structure explanation
    pdf.chapter_title('3. Code Structure Explanation')
    structure = (
        "The portfolio is consistently organized around distinct projects:\n\n"
        "- projectX_domain_analysis/: Individual analysis directories (e.g., project1_sales_analysis/).\n"
        "  * /datasets/: The generated CSV dataset used for the project.\n"
        "  * /visualizations/: Uniquely generated graph `.png`s showcasing patterns.\n"
        "  * analysis.py: Core Python script for data processing and statistical analysis.\n"
        "  * analysis.ipynb: The compiled Jupyter Notebook.\n"
        "  * report.pdf: A micro-report covering purely that domain's findings.\n\n"
        "- portfolio_dashboard/: Contains index.html, JS, and CSS to unify visualizations.\n"
        "- generate_reports.py & create_missing_files.py: Aggregating scripts handling PDF build & Notebook conversion."
    )
    pdf.chapter_body(structure)

    # 4. Explanation of how technical requirements were met
    pdf.chapter_title('4. Fulfillment of Technical Requirements')
    reqs = (
        "- Complete 5+ distinct projects: Achieved with Sales, Healthcare, Sports, Finance, and Ecom projects.\n"
        "- pandas for data manipulation: Used extensively for aggregations, pivoting, and merging data.\n"
        "- 20+ different visualizations: Produced 25 specialized plots including heatmaps, scatter, and line charts.\n"
        "- Statistical analysis & ML: RFM metrics, Readmission Predictors (Logistic Regression), K-Means clustering, and Sharpe Ratio modeling are all successfully implemented code-side.\n"
        "- Actionable business insights: Generated summary JSONs outlining KPIs like Peak Sales, High-risk Patients, Stock Volatility.\n"
        "- Professional reports & dashboards: Used FPDF for robust executive summaries and purely vanilla web-dev (HTML/CSS) for the dashboard."
    )
    pdf.chapter_body(reqs)

    # 5. Screenshots
    pdf.add_page()
    pdf.chapter_title('5. Screenshots of Working Application')
    pdf.chapter_body("Below is a screenshot of the interactive Portfolio Dashboard generated for aggregating the 5 domains, alongside an example generated visualization plot.")

    # Screenshot insertions
    # We fetch the dashboard screenshot from the brain cache and one matplotlib output
    dashboard_img = r"C:\Users\ADMIN\.gemini\antigravity\brain\abd79821-48a9-408a-bff7-2bbdd5c86db2\portfolio_top_half_full_1772714762450.png"
    viz_img = r"C:\Users\ADMIN\OneDrive\Desktop\Amulya\arenamonth3\project1_sales_analysis\visualizations\01_monthly_revenue_trend.png"

    if os.path.exists(dashboard_img):
        pdf.image(dashboard_img, x=15, w=180)
        pdf.ln(5)
        pdf.set_font('helvetica', 'I', 10)
        pdf.cell(0, 10, 'Screenshot 1: The unified HTML/CSS Dashboard Overview.', 0, 1, 'C')
        pdf.ln(10)

    if os.path.exists(viz_img):
        pdf.image(viz_img, x=40, w=130)
        pdf.ln(5)
        pdf.set_font('helvetica', 'I', 10)
        pdf.cell(0, 10, 'Screenshot 2: Sample Monthly Revenue Trend Visualization (Matplotlib/Seaborn).', 0, 1, 'C')

    pdf.output('documentation.pdf')
    print("documentation.pdf compiled successfully.")

if __name__ == '__main__':
    create_doc()
