"""
Repairs rows where 'findings' came out blank in an already-parsed xlsx.

Fully standalone - no dependency on parse_reports_to_excel.py or any other
project file. All the heading-detection logic it needs is defined right here.

For every row with blank findings, re-reads the original .md file from
OUTPUT_MD_FOLDER and grabs everything between the end of the leading
patient-info table and the Impression/Conclusion heading - without
requiring a modality/scan-type line to have matched anything. It skips
files that DO have an explicit FINDINGS/OBSERVATIONS heading (those aren't
this script's job - something else went wrong there).

Only 'findings' (and, for rows it fixes, 'needs_review'/'review_notes')
are changed. Every other column, every other row, stays exactly as it was.

Usage:
    python fix_missing_findings.py
(edit the CONFIG paths below first)
"""

import re
from pathlib import Path

import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Font, Alignment, PatternFill
from openpyxl.utils import get_column_letter

# ==========================================================
# CONFIG
# ==========================================================
PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXISTING_XLSX = PROJECT_ROOT / "results/excel/parsed_reports/parsed_reports_second.xlsx"
OUTPUT_MD_FOLDER = PROJECT_ROOT / "results/markdown"

_existing = Path(EXISTING_XLSX)
OUTPUT_XLSX = _existing.with_name(_existing.stem + "_fixed_findings.xlsx")
REPORT_TXT = _existing.with_name("findings_fix_report.txt")

# how much raw text to save per still-blank file, for diagnosis
SNIPPET_CHARS = 500

# ==========================================================
# Heading detection (self-contained copies, same rules as the main parser)
# ==========================================================
FINDINGS_HEADING_RE = re.compile(r'^(FINDINGS?|OBSERVATIONS?)\s*:?\s*$', re.IGNORECASE)
CONCLUSION_HEADING_RE = re.compile(
    r'^(IMPRESSIONS?|CONCLUSIONS?|OPINION|ADVICE|DIAGNOSIS)\s*:?\s*$', re.IGNORECASE
)


def normalize_heading(line: str) -> str:
    """Strip markdown markers (#, *, _, `, leading -) so a heading like
    '######## Impression:' or '**FINDINGS**' can be matched cleanly."""
    s = re.sub(r'^[#\*_\-\s]+', '', line)
    s = re.sub(r'[\*_`#]', '', s)
    return s.strip()


def is_table_row(line: str) -> bool:
    s = line.strip()
    return s.startswith('|') or re.match(r'^\|?[\s:\-]+\|', s) is not None


def first_content_index(lines):
    """Index of the first non-empty, non-table line (skips a leading
    patient info table)."""
    for i, l in enumerate(lines):
        if l.strip() and not is_table_row(l):
            return i
    return 0


def clean_block(block_lines):
    text = '\n'.join(block_lines).strip()
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text


def aggressive_findings_extract(lines):
    """
    Doesn't require the scan-type/modality line to have been recognized.
    Anchors the end on Impression/Conclusion and the start on the first
    real content line (after skipping any leading table block), and takes
    everything in between.
    """
    normalized = [normalize_heading(l) for l in lines]

    # if there's a genuine FINDINGS heading, leave it alone - that's not
    # this script's job, something else went wrong there
    if any(FINDINGS_HEADING_RE.match(c) for c in normalized):
        return ''

    conclusion_idx = next((i for i, c in enumerate(normalized) if CONCLUSION_HEADING_RE.match(c)), None)
    if conclusion_idx is None:
        return ''

    start = first_content_index(lines)
    while start < conclusion_idx and (not lines[start].strip() or is_table_row(lines[start])):
        start += 1

    if start >= conclusion_idx:
        return ''

    return clean_block(lines[start:conclusion_idx])


def main():
    if not Path(EXISTING_XLSX).exists():
        print(f'File not found: {EXISTING_XLSX}')
        return
    if not Path(OUTPUT_MD_FOLDER).exists():
        print(f'MD folder not found: {OUTPUT_MD_FOLDER}')
        return

    df = pd.read_excel(EXISTING_XLSX, dtype=str).fillna('')
    total = len(df)

    blank_mask = df['findings'].str.strip() == ''
    blank_idx = df.index[blank_mask].tolist()

    print(f'Loaded {total} rows. {len(blank_idx)} have blank findings. Repairing...')

    fixed_count = 0
    still_blank = []  # (source_file, reason_or_snippet)

    for idx in blank_idx:
        fname = df.at[idx, 'source_file']
        fpath = Path(OUTPUT_MD_FOLDER) / fname
        if not fpath.exists():
            still_blank.append((fname, '[source .md file not found in output folder]'))
            continue

        try:
            text = fpath.read_text(encoding='utf-8')
        except Exception as e:
            still_blank.append((fname, f'[could not read file: {e}]'))
            continue

        lines = text.splitlines()
        recovered = aggressive_findings_extract(lines)

        if recovered:
            df.at[idx, 'findings'] = recovered
            fixed_count += 1
            missing = []
            for field in ('modality', 'body_part', 'findings', 'conclusion'):
                if field in df.columns and (not df.at[idx, field] or not df.at[idx, field].strip()):
                    missing.append(field)
            if 'needs_review' in df.columns:
                df.at[idx, 'needs_review'] = str(bool(missing))
            if 'review_notes' in df.columns:
                df.at[idx, 'review_notes'] = ', '.join(f'missing {m}' for m in missing)
        else:
            still_blank.append((fname, text[:SNIPPET_CHARS]))

    df.to_excel(OUTPUT_XLSX, index=False)

    # reapply basic formatting so it's still readable
    wb = load_workbook(OUTPUT_XLSX)
    ws = wb.active
    for cell in ws[1]:
        cell.font = Font(name='Arial', bold=True, color='FFFFFF')
        cell.fill = PatternFill('solid', fgColor='4472C4')
    widths = {
        'source_file': 30, 'modality': 10, 'body_part': 16, 'findings': 60,
        'conclusion': 45, 'patient_name': 18, 'report_date': 12,
        'needs_review': 12, 'review_notes': 22, 'findings_inferred': 14,
        'raw_scan_line': 30,
    }
    headers = [c.value for c in ws[1]]
    for i, h in enumerate(headers, start=1):
        ws.column_dimensions[get_column_letter(i)].width = widths.get(h, 20)
        for r in range(2, ws.max_row + 1):
            ws.cell(row=r, column=i).alignment = Alignment(vertical='top', wrap_text=True)
            ws.cell(row=r, column=i).font = Font(name='Arial', size=10)
    ws.freeze_panes = 'A2'
    ws.auto_filter.ref = ws.dimensions
    wb.save(OUTPUT_XLSX)

    # ---- counts after repair ----
    modality_missing = int((df['modality'].str.strip() == '').sum()) if 'modality' in df.columns else None
    body_part_missing = int((df['body_part'].str.strip() == '').sum()) if 'body_part' in df.columns else None
    findings_missing = int((df['findings'].str.strip() == '').sum())
    conclusion_missing = int((df['conclusion'].str.strip() == '').sum()) if 'conclusion' in df.columns else None

    # ---- terminal report ----
    print('\n=== Findings repair report ===')
    print(f'Total rows: {total}')
    print(f'Rows that had blank findings before this pass: {len(blank_idx)}')
    print(f'Successfully repaired: {fixed_count}')
    print(f'Still blank after repair: {len(still_blank)}')

    print('\n=== Remaining missing counts (after repair) ===')
    if modality_missing is not None:
        print(f'modality missing:   {modality_missing}')
    if body_part_missing is not None:
        print(f'body_part missing:  {body_part_missing}')
    print(f'findings missing:   {findings_missing}')
    if conclusion_missing is not None:
        print(f'conclusion missing: {conclusion_missing}')

    if still_blank:
        print(f'\n{len(still_blank)} files still missing findings - raw snippets saved to:')
        print(f'  {REPORT_TXT}')

    print(f'\nNew file: {OUTPUT_XLSX}')

    # ---- detail file: just the still-blank snippets, for diagnosis ----
    with open(REPORT_TXT, 'w', encoding='utf-8') as f:
        f.write('=== Files still missing findings after repair - raw snippet ===\n')
        for fname, snippet in still_blank:
            f.write(f'\n--- {fname} ---\n{snippet}\n')


if __name__ == '__main__':
    main()