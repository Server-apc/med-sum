"""
Parses the markdown radiology reports produced by ocr_processor_new.py into a
single structured Excel file with: source_file, modality, body_part, findings,
conclusion, patient_name, report_date, needs_review, review_notes.

Usage:
    python parse_reports_to_excel.py

Edit MD_FOLDER / OUTPUT_XLSX / REVIEW_TXT below if your paths differ.
"""

import re
from collections import Counter
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter

# ==========================================================
# CONFIG
# ==========================================================
PROJECT_ROOT = Path(__file__).resolve().parents[1]
MD_FOLDER = PROJECT_ROOT / "results/markdown"
OUTPUT_XLSX = PROJECT_ROOT / "results/excel/parsed_reports/parsed_reports_second.xlsx"
REVIEW_TXT = PROJECT_ROOT / "results/review/needs_review.txt"

# ==========================================================
# REGEX / KEYWORD DEFINITIONS
# ==========================================================
MODALITY_RE = re.compile(
    r'(?P<modality>MSCT|HRCT|NCCT|CECT|CT\s*SCAN|CT|MRI|MRCP|X-?RAY|USG|'
    r'ULTRASOUND(?:\s*SCAN)?|PET-?CT|PET)\s*[:\-]?\s*'
    r'(?P<bodypart>[A-Za-z][A-Za-z0-9()/,&+.\- ]*)',
    re.IGNORECASE,
)

FINDINGS_HEADING_RE = re.compile(r'^(FINDINGS?|OBSERVATIONS?)\s*:?\s*$', re.IGNORECASE)
CONCLUSION_HEADING_RE = re.compile(
    r'^(IMPRESSIONS?|CONCLUSIONS?|OPINION|ADVICE|DIAGNOSIS)\s*:?\s*$', re.IGNORECASE
)

# Doctor / signature / letterhead block - once this is hit, everything after
# is dropped (covers "Dr. X", "M.D. (Radiology)", "Consultant Radiologist",
# "Ex. Cl. asso. ... Hospital", "Reported by", registration numbers, etc.)
SIGNATURE_RE = re.compile(
    r'^(Dr\.?\s*[A-Z]|M\.?\s?D\.?\s?\(|Consultant|Radiologist|Sonologist|Signature|'
    r'Ex\.\s*Cl\.|Reported\s*by|Reporting\s*(Doctor|Radiologist)?|Regd\.?\s*No|'
    r'Registration\s*No|DMRD|DNB\b)',
    re.IGNORECASE,
)


def left_clean(line: str) -> str:
    """Strip leading markdown heading/emphasis markers (#, *, _, -, spaces)."""
    return re.sub(r'^[#\*_\-\s]+', '', line)


def normalize_heading(line: str) -> str:
    """Fully strip markdown markers (anywhere) to test a line against a heading
    regex, e.g. '######## Impression:' -> 'Impression:', '**FINDINGS**' -> 'FINDINGS'."""
    s = left_clean(line)
    s = re.sub(r'[\*_`#]', '', s)
    return s.strip()


def is_table_row(line: str) -> bool:
    s = line.strip()
    return s.startswith('|') or re.match(r'^\|?[\s:\-]+\|', s) is not None


def parse_markdown_tables(lines):
    """Return list of dicts, one per data row, header-name -> value, for every
    markdown table found in the document (used to recover patient name/date)."""
    rows = []
    i = 0
    while i < len(lines):
        if lines[i].strip().startswith('|'):
            header_cells = [c.strip(' *') for c in lines[i].strip().strip('|').split('|')]
            j = i + 1
            if j < len(lines) and re.match(r'^\|?[\s:\-]+\|', lines[j].strip()):
                j += 1
                while j < len(lines) and lines[j].strip().startswith('|'):
                    data_cells = [c.strip(' *') for c in lines[j].strip().strip('|').split('|')]
                    row = dict(zip(header_cells, data_cells))
                    rows.append(row)
                    j += 1
                i = j
                continue
        i += 1
    return rows


def find_scan_type(lines):
    """Search the lines before any FINDINGS/IMPRESSION heading for a modality/
    body-part line. Returns (modality, body_part, raw_line, line_index)."""
    for i, line in enumerate(lines):
        clean = normalize_heading(line)
        if not clean or is_table_row(line):
            continue
        if FINDINGS_HEADING_RE.match(clean) or CONCLUSION_HEADING_RE.match(clean):
            break
        m = MODALITY_RE.match(clean)
        if m:
            modality_raw = m.group('modality').upper()
            bodypart_raw = m.group('bodypart')
            bodypart_raw = re.sub(r'\(.*$', '', bodypart_raw).strip(' :-\t')
            if re.search(r'MRI|MRCP', modality_raw):
                modality = 'MRI'
            elif re.search(r'X-?RAY', modality_raw):
                modality = 'X-RAY'
            elif re.search(r'USG|ULTRASOUND', modality_raw):
                modality = 'USG'
            elif re.search(r'PET', modality_raw):
                modality = 'PET-CT'
            else:
                modality = 'CT'
            return modality, bodypart_raw, clean, i
    return None, None, None, None


def first_content_index(lines):
    """Index of the first non-empty, non-table line (skips a leading patient
    info table when there's no scan-type line to anchor on)."""
    for i, l in enumerate(lines):
        if l.strip() and not is_table_row(l):
            return i
    return 0


def clean_block(block_lines):
    text = '\n'.join(block_lines).strip()
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text


def split_sections(lines, scan_line_idx):
    """
    Locates the FINDINGS heading, IMPRESSION/CONCLUSION heading, and the
    first signature/letterhead line (by index), each matched against ANY
    heading style - '#', '##', '**', plain text - regardless of how many
    '#' prefix it has. This is what makes an Impression heading buried
    mid-way through a findings block correctly cut findings off there.

    Fallback: many reports never label "FINDINGS" at all - the descriptive
    text just sits directly between the scan-type line and "IMPRESSION".
    When no FINDINGS heading exists but an IMPRESSION/CONCLUSION heading
    does, everything from right after the scan-type line (or after the
    leading patient-info table, if no scan line was found either) up to
    that heading is treated as findings automatically.

    Returns (findings_text, conclusion_text, findings_was_inferred).
    """
    normalized = [normalize_heading(l) for l in lines]

    findings_idx = next((i for i, c in enumerate(normalized) if FINDINGS_HEADING_RE.match(c)), None)
    conclusion_idx = next((i for i, c in enumerate(normalized) if CONCLUSION_HEADING_RE.match(c)), None)
    signature_idx = next((i for i, c in enumerate(normalized) if c and SIGNATURE_RE.match(c)), None)

    findings_end = conclusion_idx if conclusion_idx is not None else (signature_idx if signature_idx is not None else len(lines))
    conclusion_end = signature_idx if signature_idx is not None else len(lines)

    findings_inferred = False

    if findings_idx is not None:
        findings_lines = lines[findings_idx + 1: findings_end]
    elif conclusion_idx is not None:
        # No explicit FINDINGS heading - fall back to "everything after the
        # scan-type line (or patient table) up to IMPRESSION/CONCLUSION".
        start = scan_line_idx + 1 if scan_line_idx is not None else first_content_index(lines)
        findings_lines = lines[start: conclusion_idx]
        findings_inferred = bool(clean_block(findings_lines))
    else:
        findings_lines = []

    if conclusion_idx is not None:
        conclusion_lines = lines[conclusion_idx + 1: conclusion_end]
    else:
        conclusion_lines = []

    return clean_block(findings_lines), clean_block(conclusion_lines), findings_inferred


def parse_report(text: str, filename: str) -> dict:
    lines = text.splitlines()

    modality, body_part, raw_scan_line, scan_line_idx = find_scan_type(lines)
    findings, conclusion, findings_inferred = split_sections(lines, scan_line_idx)

    patient_name, report_date = None, None
    for row in parse_markdown_tables(lines):
        for k, v in row.items():
            kl = k.lower()
            if patient_name is None and 'name' in kl:
                patient_name = v.strip(' *') or None
            if report_date is None and 'date' in kl:
                report_date = v.strip(' *') or None

    missing = []
    if not modality:
        missing.append('modality')
    if not body_part:
        missing.append('body_part')
    if not findings:
        missing.append('findings')
    if not conclusion:
        missing.append('conclusion')

    return {
        'source_file': filename,
        'modality': modality or '',
        'body_part': body_part or '',
        'findings': findings,
        'conclusion': conclusion,
        'patient_name': patient_name or '',
        'report_date': report_date or '',
        'needs_review': bool(missing),
        'review_notes': ', '.join(f'missing {m}' for m in missing),
        'findings_inferred': findings_inferred,
        'raw_scan_line': raw_scan_line or '',
    }


def main():
    md_files = sorted(Path(MD_FOLDER).glob('*.md'))
    if not md_files:
        print(f'No .md files found in {MD_FOLDER}')
        return

    print(f'Parsing {len(md_files)} files...')
    records = []
    for fp in md_files:
        try:
            text = fp.read_text(encoding='utf-8')
        except Exception as e:
            records.append({
                'source_file': fp.name, 'modality': '', 'body_part': '',
                'findings': '', 'conclusion': '', 'patient_name': '',
                'report_date': '', 'needs_review': True,
                'review_notes': f'could not read file: {e}',
                'findings_inferred': False, 'raw_scan_line': '',
            })
            continue
        records.append(parse_report(text, fp.name))

    df = pd.DataFrame(records, columns=[
        'source_file', 'modality', 'body_part', 'findings', 'conclusion',
        'patient_name', 'report_date', 'needs_review', 'review_notes',
        'findings_inferred', 'raw_scan_line',
    ])

    # ---- terminal summary: per-field missing counts ----
    missing_counts = Counter()
    for r in records:
        for field in ('modality', 'body_part', 'findings', 'conclusion'):
            if not r[field]:
                missing_counts[field] += 1

    n_review = int(df['needs_review'].sum())
    n_clean = len(df) - n_review

    print('\n--- Parse summary ---')
    print(f'Total files parsed: {len(df)}')
    print(f'Clean (all 4 fields present): {n_clean}')
    print(f'Flagged for review: {n_review}')
    print('Missing counts by field:')
    for field in ('modality', 'body_part', 'findings', 'conclusion'):
        print(f'  {field} missing: {missing_counts[field]}')
    n_inferred = int(df['findings_inferred'].sum())
    print(f'Findings recovered without an explicit heading (unlabeled body text): {n_inferred}')

    # ---- text file of filenames needing review ----
    review_rows = df[df['needs_review']]
    Path(REVIEW_TXT).parent.mkdir(parents=True, exist_ok=True)
    with open(REVIEW_TXT, 'w', encoding='utf-8') as f:
        for _, row in review_rows.iterrows():
            f.write(f"{row['source_file']}\t{row['review_notes']}\n")
    print(f'\nReview list written to: {REVIEW_TXT}')

    # ---- write formatted Excel ----
    wb = Workbook()
    ws = wb.active
    ws.title = 'Reports'

    headers = list(df.columns)
    ws.append(headers)
    for cell in ws[1]:
        cell.font = Font(name='Arial', bold=True, color='FFFFFF')
        cell.fill = PatternFill('solid', fgColor='4472C4')
        cell.alignment = Alignment(vertical='center')

    review_fill = PatternFill('solid', fgColor='FFF2CC')

    for _, row in df.iterrows():
        ws.append([row[h] for h in headers])
        r = ws.max_row
        if row['needs_review']:
            for c in range(1, len(headers) + 1):
                ws.cell(row=r, column=c).fill = review_fill
        for c in range(1, len(headers) + 1):
            ws.cell(row=r, column=c).font = Font(name='Arial', size=10)
            ws.cell(row=r, column=c).alignment = Alignment(vertical='top', wrap_text=True)

    widths = {
        'source_file': 30, 'modality': 10, 'body_part': 16, 'findings': 60,
        'conclusion': 45, 'patient_name': 18, 'report_date': 12,
        'needs_review': 12, 'review_notes': 22, 'findings_inferred': 14,
        'raw_scan_line': 30,
    }
    for i, h in enumerate(headers, start=1):
        ws.column_dimensions[get_column_letter(i)].width = widths.get(h, 20)

    ws.freeze_panes = 'A2'
    ws.auto_filter.ref = ws.dimensions

    Path(OUTPUT_XLSX).parent.mkdir(parents=True, exist_ok=True)
    wb.save(OUTPUT_XLSX)
    print(f'Saved: {OUTPUT_XLSX}')


if __name__ == '__main__':
    main()