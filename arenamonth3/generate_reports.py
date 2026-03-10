import json
import os
from fpdf import FPDF

class PortfolioReport(FPDF):
    def header(self):
        self.set_fill_color(15, 23, 42)
        self.rect(0, 0, 210, 40, 'F')
        self.set_font('helvetica', 'B', 24)
        self.set_text_color(255, 255, 255)
        self.cell(0, 25, 'DATA ANALYSIS PORTFOLIO', 0, 1, 'C')
        self.set_font('helvetica', 'I', 12)
        self.cell(0, 5, 'Executive Summary & Insights Report', 0, 1, 'C')
        self.ln(15)

    def footer(self):
        self.set_y(-15)
        self.set_font('helvetica', 'I', 8)
        self.set_text_color(128)
        self.cell(0, 10, f'Page {self.page_no()}', 0, 0, 'C')

def generate_pdf():
    pdf = PortfolioReport()
    pdf.set_auto_page_break(auto=True, margin=15)
    
    with open('portfolio_summary.json') as f:
        data = json.load(f)
    
    pdf.add_page()
    pdf.set_font('helvetica', 'B', 16)
    pdf.set_text_color(30, 41, 59)
    pdf.cell(0, 10, 'Portfolio Overview', 0, 1)
    pdf.ln(5)
    
    pdf.set_font('helvetica', '', 11)
    pdf.set_text_color(51, 65, 85)
    intro = ("This portfolio showcases 5 comprehensive data analysis projects across different business domains. "
             "Each project involves end-to-end data processing, statistical analysis, visualization, and actionable business insights.")
    pdf.multi_cell(0, 6, intro)
    pdf.ln(10)
    
    for folder, summary in data.items():
        name = summary.get('project', folder.replace('_', ' ').title())
        pdf.set_fill_color(241, 245, 249)
        pdf.set_font('helvetica', 'B', 14)
        pdf.cell(0, 10, f' Project: {name}', 1, 1, 'L', fill=True)
        pdf.ln(5)
        
        pdf.set_font('helvetica', 'B', 10)
        pdf.cell(50, 8, 'Metric', 1)
        pdf.cell(0, 8, 'Value', 1, 1)
        
        pdf.set_font('helvetica', '', 10)
        for k, v in summary.items():
            if k == 'project' or k == 'annual_returns': continue
            label = k.replace('_', ' ').title()
            val = str(v)
            if 'INR' in k: val = f"Rs {v:,}"
            pdf.cell(50, 8, label, 1)
            pdf.cell(0, 8, val, 1, 1)
        
        pdf.ln(10)
        if pdf.get_y() > 220:
            pdf.add_page()

    pdf.output('executive_summary.pdf')

if __name__ == '__main__':
    generate_pdf()
    print("[OK] executive_summary.pdf created")
