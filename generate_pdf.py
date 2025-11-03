#!/usr/bin/env python3
"""
Convert markdown evaluation report to PDF
"""

import markdown
from weasyprint import HTML, CSS
from weasyprint.text.fonts import FontConfiguration

# Read the markdown file
with open('PROJECT_EVALUATION_REPORT.md', 'r', encoding='utf-8') as f:
    md_content = f.read()

# Convert markdown to HTML
html_content = markdown.markdown(
    md_content,
    extensions=['tables', 'fenced_code', 'codehilite']
)

# Add HTML structure with CSS styling
full_html = f"""
<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <title>Data Science Project Evaluation Report</title>
    <style>
        @page {{
            size: letter;
            margin: 0.75in;
        }}

        body {{
            font-family: 'Helvetica', 'Arial', sans-serif;
            font-size: 11pt;
            line-height: 1.6;
            color: #333;
        }}

        h1 {{
            color: #2c3e50;
            font-size: 24pt;
            margin-top: 0;
            padding-bottom: 10px;
            border-bottom: 3px solid #3498db;
        }}

        h2 {{
            color: #2c3e50;
            font-size: 18pt;
            margin-top: 30px;
            margin-bottom: 15px;
            border-bottom: 2px solid #95a5a6;
            padding-bottom: 5px;
        }}

        h3 {{
            color: #34495e;
            font-size: 14pt;
            margin-top: 20px;
            margin-bottom: 10px;
        }}

        h4 {{
            color: #34495e;
            font-size: 12pt;
            margin-top: 15px;
            margin-bottom: 8px;
        }}

        p {{
            margin: 10px 0;
            text-align: justify;
        }}

        ul, ol {{
            margin: 10px 0;
            padding-left: 30px;
        }}

        li {{
            margin: 5px 0;
        }}

        table {{
            width: 100%;
            border-collapse: collapse;
            margin: 15px 0;
            font-size: 10pt;
        }}

        th {{
            background-color: #3498db;
            color: white;
            padding: 10px;
            text-align: left;
            font-weight: bold;
        }}

        td {{
            padding: 8px;
            border: 1px solid #ddd;
        }}

        tr:nth-child(even) {{
            background-color: #f9f9f9;
        }}

        strong {{
            color: #2c3e50;
        }}

        code {{
            background-color: #f4f4f4;
            padding: 2px 5px;
            border-radius: 3px;
            font-family: 'Courier New', monospace;
            font-size: 10pt;
        }}

        pre {{
            background-color: #f4f4f4;
            padding: 10px;
            border-radius: 5px;
            overflow-x: auto;
        }}

        hr {{
            border: none;
            border-top: 1px solid #bdc3c7;
            margin: 20px 0;
        }}

        blockquote {{
            border-left: 4px solid #3498db;
            padding-left: 15px;
            margin: 15px 0;
            color: #555;
            font-style: italic;
        }}

        .page-break {{
            page-break-after: always;
        }}
    </style>
</head>
<body>
    {html_content}
</body>
</html>
"""

# Configure fonts
font_config = FontConfiguration()

# Generate PDF
HTML(string=full_html).write_pdf(
    'PROJECT_EVALUATION_REPORT.pdf',
    font_config=font_config
)

print("✅ PDF generated successfully: PROJECT_EVALUATION_REPORT.pdf")
