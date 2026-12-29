"""Phase F — Test PDF and CSV generation from DB investigation."""
import sys
sys.path.insert(0, '.')

from database.connection import initialize_database
initialize_database()

from database.connection import get_db
from database.repositories.investigation_repository import get_investigations
from reports.generators.report_formatter import format_investigation
from reports.generators.pdf_generator import generate_pdf
from reports.generators.csv_generator import generate_csv_single
import os

with get_db() as db:
    result = get_investigations(db, limit=1)

if not result['items']:
    print("No investigations in DB — run test_phase_e.py first.")
    sys.exit(1)

inv = result['items'][0]
print(f"Found investigation: @{inv['username']} → {inv['prediction']}")
print()

formatted = format_investigation(inv)
print(f"Formatted:")
print(f"  Filename:     {formatted['filename']}")
print(f"  CSV Filename: {formatted['csv_filename']}")
print(f"  Confidence:   {formatted['confidence_pct']}")
print(f"  Risk Color:   {formatted['risk_color']}")
print()
print(f"Executive Summary (excerpt):")
print(formatted['executive_summary'][:250])
print()

# Generate PDF
print("Generating PDF...")
pdf_path = generate_pdf(formatted)
pdf_size = os.path.getsize(pdf_path)
print(f"PDF saved: {pdf_path}")
print(f"PDF size:  {pdf_size:,} bytes ({pdf_size//1024} KB)")
print()

# Generate CSV
print("Generating CSV...")
csv_path = generate_csv_single(formatted)
csv_size = os.path.getsize(csv_path)
print(f"CSV saved: {csv_path}")
print(f"CSV size:  {csv_size} bytes")
print()
print("Phase F Test PASSED ✓")
