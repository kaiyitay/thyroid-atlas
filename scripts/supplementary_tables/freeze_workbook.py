#!/usr/bin/env python3
"""Freeze the submitted supplementary workbook.

Run this only after consolidate_workbook.py and editorial_pass.py have both run and
the workbook has been checked.  It does not change the workbook: it records what is in it, so that
a later version can be shown to differ and the submitted state can be reproduced.

Two kinds of checksum are written, because they answer different questions.

  file_sha256    the bytes of the .xlsx.  Changes if the file is re-saved at all, even with no
                 change to its contents, because the zip container stores timestamps.
  content_sha256 a hash of the cell values themselves, every cell of every sheet rendered to text
                 in row-major order with a unit separator between cells.  Unchanged by a re-save,
                 so this is the one that says whether the data are the same.  The same digest is
                 computed per sheet, so a difference can be localised to the table that holds it.

Outputs, all under results/v3_figures/supp_tables/backup/
    Supplementary_Tables_frozen_<YYYY-MM-DD>.xlsx   the frozen copy
    supplement_freeze_manifest.tsv                  per-sheet rows, columns, blocks and digest
    supplement_freeze_summary.tsv                   one row: the workbook-level record
"""
import sys, os, shutil, hashlib, datetime
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = f'{ROOT}/results/v3_figures/supp_tables'
BACKUP = f'{OUT}/backup'
XLSX = f'{OUT}/Supplementary_Tables.xlsx'


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def sheet_digest(frame):
    """A hash of the cell values, independent of how the file was written.

    Every cell is rendered with repr-free str() and joined by U+001F, a separator that cannot
    occur in a cell, so that two different layouts cannot collide by concatenation.  Missing cells
    render as the empty string, so a trailing empty column does not change the digest of the data
    beside it."""
    h = hashlib.sha256()
    for row in frame.itertuples(index=False, name=None):
        h.update('\x1f'.join('' if pd.isna(c) else str(c) for c in row).encode())
        h.update(b'\x1e')
    return h.hexdigest()


def count_blocks(frame):
    """Blocks are separated by fully blank rows; the three header lines are not a block."""
    body = frame.iloc[3:]
    n, prev_blank = 0, True
    for _, r in body.iterrows():
        blank = r.isna().all()
        if prev_blank and not blank:
            n += 1
        prev_blank = blank
    return n


def main():
    if not os.path.exists(XLSX):
        sys.exit(f'{XLSX} does not exist; run consolidate_workbook and source_data_workbook first')
    today = datetime.date.today().isoformat()
    frozen = f'{BACKUP}/Supplementary_Tables_frozen_{today}.xlsx'

    xl = pd.ExcelFile(XLSX)
    rows, whole = [], hashlib.sha256()
    for sheet in xl.sheet_names:
        d = xl.parse(sheet, header=None)
        dig = sheet_digest(d)
        whole.update(sheet.encode()); whole.update(b'\x1d'); whole.update(dig.encode())
        rows.append(dict(sheet=sheet,
                         title='' if sheet == 'Contents' else
                               str(d.iloc[0, 0]).split(' | ', 1)[-1],
                         n_blocks=0 if sheet == 'Contents' else count_blocks(d),
                         n_rows=int(len(d)), n_columns=int(d.shape[1]),
                         content_sha256_16=dig[:16]))
    M = pd.DataFrame(rows)
    M.to_csv(f'{BACKUP}/supplement_freeze_manifest.tsv', sep='\t', index=False)

    shutil.copy2(XLSX, frozen)

    log = f'{BACKUP}/editorial_change_log.tsv'
    n_changes = len(pd.read_csv(log, sep='\t')) if os.path.exists(log) else -1
    S = pd.DataFrame([dict(
        frozen_on=today,
        workbook=os.path.basename(XLSX),
        frozen_copy=os.path.basename(frozen),
        n_sheets=len(xl.sheet_names),
        n_tables=len([s for s in xl.sheet_names if s != 'Contents']),
        n_rows_total=int(M.n_rows.sum()),
        n_editorial_changes=n_changes,
        content_sha256=whole.hexdigest(),
        file_sha256=sha256_file(XLSX))])
    S.to_csv(f'{BACKUP}/supplement_freeze_summary.tsv', sep='\t', index=False)

    print(M.to_string(index=False))
    print()
    for k, v in S.iloc[0].items():
        print(f'  {k:22s} {v}')
    print(f'\nwrote {frozen}')
    print(f'wrote {BACKUP}/supplement_freeze_manifest.tsv')
    print(f'wrote {BACKUP}/supplement_freeze_summary.tsv')


if __name__ == '__main__':
    main()
