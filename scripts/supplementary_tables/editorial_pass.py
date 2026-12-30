#!/usr/bin/env python3
"""Editorial pass over the submitted supplementary workbook.

Fourth and final stage.  `build_atlas_and_discovery_tables` -> `build_full_workbook` build the full 58-tab workbook, `consolidate_workbook` reduces it to
the submitted 30.  This stage changes no analysis: it corrects titles, captions and subsection
headings so that each one describes the columns beneath it, renames and removes columns, replaces
internal flag vocabulary with the measured quantity or the decision taken, and moves superseded and
duplicated material to backup.

    python3 scripts/supplementary_tables/consolidate_workbook.py   # builds the submitted 30-tab workbook
    python3 scripts/supplementary_tables/editorial_pass.py           # applies the editorial pass

This stage ALWAYS reads `backup/Supplementary_Tables_preeditorial.xlsx`, the pristine copy that
consolidate_workbook writes, and never the live workbook.  Re-running it is therefore idempotent: it cannot read
its own output and compound its own renames.

Four kinds of change carry a numerical consequence, and each is recorded in the change log:

  S13 block 4   `n_patients` and `patient_gini` were computed with `value_counts()` on a categorical
                column, which counts every patient category including the zeros.  Both are
                recomputed over the patients that contribute at least one cell.  Block 5's two
                `patient_gini` rows are recomputed from the corrected metric.
  S14 block 3   `deduplicated_cells` read a file byte-identical to the pre-deduplication one, so it
                was never a post-deduplication count.  The column is removed.
  S12b block 2  a Spearman of exactly 1.0 at n = 6 made the t-approximation divide by zero and print
                P = 0.  Replaced by the exact two-sided permutation probability, 2/6! = 0.0028.
  S10f          the two anonymous `rho` vectors are summarised, and the gene-exclusion and
                alternative-axis controls the caption promises are restored from the output the
                Methods already cite.

Outputs
    supp_tables/Supplementary_Tables.xlsx                        the submitted workbook, edited
    supp_tables/backup/Supplementary_Tables_preeditorial.xlsx    its input, untouched
    supp_tables/backup/Editorial_removed.xlsx                    every removed column and block
    supp_tables/backup/editorial_change_log.tsv                  old -> new, one row per change
    supp_tables/backup/build_metadata.tsv                        the per-table citation and source
    supp_tables/tsv/                                             mirror of the edited workbook
"""
import os
import re
import sys

import numpy as np
import openpyxl
import pandas as pd
from openpyxl.styles import Alignment, Font

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = f'{ROOT}/results'
OUT = f'{RES}/v3_figures/supp_tables'
XLSX = f'{OUT}/Supplementary_Tables.xlsx'
BACKUP = f'{OUT}/backup'
TSV = f'{OUT}/tsv'
SRC = f'{BACKUP}/Supplementary_Tables_preeditorial.xlsx'

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from supplementary_tables.editorial_spec import (EDITS, CONTENTS_NOTE, # noqa: E402
                                  _published_labels)


# ----------------------------------------------------------------------------- reading the input
def _read_sheets(path):
    """{sheet: DataFrame} with every cell exactly as Excel stores it.

    Not pd.read_excel: it infers one type per SHEET column, and a sheet here stacks several blocks
    in the same columns.  Where one block has a boolean column and another has a number at the same
    position, pandas unifies them and the number becomes a boolean - in Table S8c column 7 that
    turned the sensitivity analysis's max_abs_OR_change of 0.0 into False.  dtype=object does not
    prevent it.  openpyxl returns the stored value and type, so reading cell by cell does.
    """
    wb = openpyxl.load_workbook(path, data_only=True)
    out = {}
    for sh in wb.sheetnames:
        rows = [[c.value for c in r] for r in wb[sh].iter_rows()]
        width = max((len(r) for r in rows), default=0)
        out[sh] = pd.DataFrame([r + [None] * (width - len(r)) for r in rows]).replace({None: np.nan})
    wb.close()
    return out


def read_workbook(path):
    """{tab: (meta, [(caption, frame)])} for the consolidated 30-tab form.

    consolidate_workbook writes four header lines and a spacer, then each block: a `Block n | caption` row where
    the tab has more than one, the column header row, and the data rows, blocks separated by one
    blank row.
    """
    raw = _read_sheets(path)
    out = {}
    for tab, d in raw.items():
        if tab == 'Contents':
            continue
        # consolidate_workbook writes five header lines (title, legend, first cited, source, spacer); this stage
        # writes three (title, caption, spacer), the citation and source having moved to
        # backup/build_metadata.tsv.  Detect which, so the same reader serves both.
        pre = str(d.iloc[2, 0]).startswith('First cited: ')
        meta = dict(title=str(d.iloc[0, 0]).split(' | ', 1)[-1], legend=str(d.iloc[1, 0]),
                    cited=re.sub(r'^First cited: ', '', str(d.iloc[2, 0])) if pre else '',
                    source=re.sub(r'^Source: ', '', str(d.iloc[3, 0])) if pre else '')
        body = d.iloc[5 if pre else 3:].reset_index(drop=True)
        blank = body.isna().all(axis=1)
        spans, start = [], None
        for i in range(len(body)):
            if blank[i]:
                if start is not None:
                    spans.append((start, i))
                    start = None
            elif start is None:
                start = i
        if start is not None:
            spans.append((start, len(body)))
        blocks = []
        for s, e in spans:
            b = body.iloc[s:e].reset_index(drop=True)
            cap = None
            # A subsection heading is a row with text in the first cell and nothing beside it.
            # consolidate_workbook prefixes it "Block n | "; this stage writes the heading alone.
            if b.iloc[0, 1:].isna().all() and len(b) > 1:
                cap = str(b.iloc[0, 0]).split(' | ', 1)[-1]
                b = b.iloc[1:].reset_index(drop=True)
                if len(b) == 0:
                    continue
            b.columns = [str(x) for x in b.iloc[0]]
            frame = b.iloc[1:].reset_index(drop=True).dropna(axis=1, how='all')
            blocks.append((cap, frame))
        out[tab] = (meta, blocks)
    return out


def rd(path):
    p = f'{RES}/{path}'
    if not os.path.exists(p) and os.path.exists(p + '.gz'):
        p += '.gz'
    return pd.read_csv(p, sep='\t')


# ------------------------------------------------------------------------------ applying one edit
LOG = []
REMOVED = {}


def note(tab, block, kind, old, new, why):
    LOG.append(dict(tab=tab, block=block, change=kind, old=old, new=new, reason=why))


def stash(tab, label, frame):
    """Keep removed material, unedited, for the backup workbook."""
    REMOVED.setdefault(tab, []).append((label, frame))


# ------------------------------------------------- one name for a state, in every reader-facing table
# A state was identified in most tables by its pipeline id alone ('Stroma_1'), and by its published
# name in only three (S5a, S12a, S12c). A reader could not tell from Table S9a which state
# 'Malignant_11' is without going back to S5a. Every block that carries state ids now carries the
# published name beside them, and the parent TME population where the block does not already name
# it. The id is kept: it is the permanent identifier the code and the deposited data use, and the
# name is the reader's handle, so both are needed and they live in separate columns.
#
# The names come from _published_labels(), which reads Table S5a of this stage's pristine input, so
# a table cannot disagree with the catalogue. figure_style.bio_label resolves to the same strings, so
# the figures cannot disagree with the tables either.
# Malignant_ATC_0 carries an extra segment, so the pattern allows one.
STATE_ID = re.compile(r'^(?:Malignant|TNK|B|Myeloid|Stroma|Endothelial)(?:_[A-Za-z]+)?_\d+$')
_POP = None


def _state_pop():
    global _POP
    if _POP is None:
        h = pd.read_csv(f'{RES}/v5_states/table_population_hierarchy.tsv', sep='\t')
        _POP = dict(zip(h.state, h.population))
    return _POP


def name_state_columns(tab, block, frame):
    """Insert `state_name` (and `parent_population`) beside any column of raw state ids."""
    lab, pops = _published_labels(), _state_pop()
    have_pop = any(c in frame.columns for c in ('population', 'parent_population',
                                                'final_population', 'modal_population',
                                                'population_assigned_by_the_marker_and_profile_procedure'))
    # Score every column and take the one carrying the most state ids, not the first that matches:
    # Table S7a has a 125-row state_id column and a reassigned_state_id column with one entry, and
    # taking the first match put the name beside the wrong one. A column qualifies on a majority
    # rather than on every value, because one id (Malignant_ATC_0) is a discarded candidate.
    cand = []
    for col in frame.columns:
        v = frame[col].astype(str)
        ids = v[v.ne('nan') & v.ne('')]
        if ids.empty:
            continue
        hit = ids.map(lambda x: bool(STATE_ID.match(x)))
        if hit.mean() >= 0.5 and hit.sum() >= 3:
            cand.append((int(hit.sum()), -frame.columns.get_loc(col), col))
    for _, _, col in sorted(cand, reverse=True)[:1]:
        v = frame[col].astype(str)
        at = frame.columns.get_loc(col)
        if at + 1 < len(frame.columns) and frame.columns[at + 1] in ('state_name', 'state_label'):
            continue                                   # already named, e.g. S5a, S12a, S12c
        names = [lab.get(x, '') for x in v]
        if not any(names):
            continue                                   # e.g. S4a block 8, states excluded from the
                                                       # catalogue, which have no published name
        frame.insert(at + 1, 'state_name', names)
        note(tab, block, 'column added', col, 'state_name',
             'the published state name from Supplementary Table S5a, so the table can be read '
             'without looking the identifier up')
        if not have_pop:
            frame.insert(at + 2, 'parent_population', [pops.get(x, '') for x in v])
            note(tab, block, 'column added', col, 'parent_population',
                 'the TME population containing the state; blank for the malignant states and for '
                 'a state in no population')
            have_pop = True
    return frame


def apply_block(tab, i, cap, frame, spec):
    """One block's edit spec -> (caption, frame).  `spec` keys are all optional."""
    cap_new = spec.get('heading', cap)
    if cap_new != cap and cap is not None:
        note(tab, f'block {i + 1}', 'heading', cap, cap_new, spec.get('why', ''))

    # rows dropped to backup, by a predicate on the frame
    if 'drop_rows' in spec:
        mask = spec['drop_rows'](frame)
        if mask.any():
            stash(tab, f'block {i + 1} rows removed', frame[mask].copy())
            note(tab, f'block {i + 1}', 'rows to backup', f'{int(mask.sum())} rows',
                 f'{int((~mask).sum())} kept', spec.get('why_rows', ''))
            frame = frame[~mask].reset_index(drop=True)

    # whole-frame replacement or recomputation, after row filtering
    if 'replace' in spec:
        frame = spec['replace'](frame)

    # value relabelling, per column
    for col, mapping in spec.get('values', {}).items():
        if col in frame.columns:
            before = frame[col].astype(str)
            frame[col] = before.map(lambda v: mapping.get(v, v))
            for k, v in mapping.items():
                if (before == k).any():
                    note(tab, f'block {i + 1}', 'value', f'{col} = {k}', v, spec.get('why', ''))

    # columns removed
    gone = [c for c in spec.get('drop', []) if c in frame.columns]
    if gone:
        stash(tab, f'block {i + 1} columns removed', frame[gone].copy())
        for c in gone:
            note(tab, f'block {i + 1}', 'column removed', c, '-',
                 spec.get('drop_why', {}).get(c, spec.get('why', '')))
        frame = frame.drop(columns=gone)

    # columns renamed
    ren = {k: v for k, v in spec.get('rename', {}).items() if k in frame.columns}
    for k, v in ren.items():
        note(tab, f'block {i + 1}', 'column renamed', k, v, spec.get('why', ''))
    frame = frame.rename(columns=ren)

    if 'order' in spec:
        keep = [c for c in spec['order'] if c in frame.columns]
        frame = frame[keep + [c for c in frame.columns if c not in keep]]
    frame = name_state_columns(tab, f'block {i + 1}', frame)
    return cap_new, frame


def apply_table(tab, meta, blocks, spec):
    title = spec.get('title', meta['title'])
    if title != meta['title']:
        note(tab, '-', 'title', meta['title'], title, spec.get('why', ''))
    caption = spec.get('caption', meta['legend'])
    if caption != meta['legend']:
        note(tab, '-', 'caption', 'rewritten', '(see workbook)', spec.get('why', ''))
    # A short note under the caption, for detail a reader needs but that would bloat the caption.
    footnote = spec.get('footnote')
    if footnote:
        note(tab, '-', 'footnote', '-', '(see workbook)', spec.get('footnote_why', ''))

    bspecs = spec.get('blocks', {})
    # blocks removed wholesale
    for i in sorted(spec.get('drop_blocks', {})):
        cap, frame = blocks[i]
        stash(tab, f'block {i + 1} | {cap or "whole table"}', frame)
        note(tab, f'block {i + 1}', 'block to backup', cap or 'whole table',
             f'{len(frame)} rows', spec['drop_blocks'][i])

    out = []
    for i, (cap, frame) in enumerate(blocks):
        if i in spec.get('drop_blocks', {}):
            continue
        out.append(apply_block(tab, i, cap, frame, bspecs.get(i, {})))

    # blocks restored or added, each (position, caption, builder, why)
    for pos, cap, build, why in spec.get('add_blocks', []):
        frame = build()
        out.insert(pos if pos >= 0 else len(out), (cap, frame))
        note(tab, f'new block at {pos + 1}', 'block restored', '-',
             f'{cap} ({len(frame)} rows)', why)
    return title, caption, footnote, out


# ------------------------------------------------------------------------------------- the writer
def write_workbook(built, meta_rows):
    os.makedirs(TSV, exist_ok=True)
    for f in os.listdir(TSV):
        if f.endswith('.tsv'):
            os.remove(f'{TSV}/{f}')
    contents = []
    with pd.ExcelWriter(XLSX, engine='openpyxl') as xl:
        pd.DataFrame().to_excel(xl, sheet_name='Contents', index=False)
        for tab, title, caption, footnote, blocks in built:
            head = [f'Supplementary {tab} | {title}', caption] + ([footnote] if footnote else []) + ['']
            pd.DataFrame([[h] for h in head]).to_excel(
                xl, sheet_name=tab, index=False, header=False)
            r0 = len(head)
            for i, (cap, frame) in enumerate(blocks):
                if cap is not None and len(blocks) > 1:
                    pd.DataFrame([[cap]]).to_excel(
                        xl, sheet_name=tab, index=False, header=False, startrow=r0)
                    r0 += 1
                frame.to_excel(xl, sheet_name=tab, index=False, startrow=r0)
                r0 += len(frame) + 2
                fn = f'{tab.replace(" ", "_")}{"" if len(blocks) == 1 else f"_{i + 1}"}.tsv'
                frame.to_csv(f'{TSV}/{fn}', sep='\t', index=False)
            contents.append((tab, title))
        ws = xl.book['Contents']
        ws.cell(1, 1, 'Supplementary Tables')
        ws.cell(2, 1, CONTENTS_NOTE)
        for j, h in enumerate(['Table', 'Title'], start=1):
            ws.cell(4, j, h)
        for i, row in enumerate(contents, start=5):
            for j, v in enumerate(row, start=1):
                ws.cell(i, j, v)
        for sh in xl.book.worksheets:
            sh['A1'].font = Font(bold=True, size=12)
            sh['A2'].alignment = Alignment(wrap_text=True, vertical='top')
            if sh.title == 'Contents':
                for c in sh[4]:
                    c.font = Font(bold=True)
                sh.column_dimensions['A'].width = 12
                sh.column_dimensions['B'].width = 90
                sh.freeze_panes = 'A5'
            else:
                sh.merge_cells(start_row=2, start_column=1, end_row=2,
                               end_column=min(max(sh.max_column, 1), 12))
                sh.row_dimensions[2].height = 75
                sh.freeze_panes = 'A5'

    pd.DataFrame(meta_rows, columns=['table', 'title', 'first_cited', 'source']).to_csv(
        f'{BACKUP}/build_metadata.tsv', sep='\t', index=False)


def main():
    if not os.path.exists(SRC):
        sys.exit(f'{SRC} not found; run scripts/supplementary_tables/consolidate_workbook.py first')
    full = read_workbook(SRC)
    print(f'read {SRC} ({len(full)} tables)')

    built, meta_rows, untouched = [], [], []
    for tab, (meta, blocks) in full.items():
        spec = EDITS.get(tab)
        if spec is None:
            untouched.append(tab)
            spec = {}
        title, caption, footnote, out = apply_table(tab, meta, blocks, spec)
        built.append((tab, title, caption, footnote, out))
        meta_rows.append((tab, title, meta['cited'], meta['source']))
        n = sum(len(f) for _, f in out)
        print(f'  {tab:<12s} {len(out)} block(s), {n:>6d} rows'
              f'{"   [no editorial entry yet]" if not spec else ""}')

    write_workbook(built, meta_rows)

    CH = pd.DataFrame(LOG, columns=['tab', 'block', 'change', 'old', 'new', 'reason'])
    CH.to_csv(f'{BACKUP}/editorial_change_log.tsv', sep='\t', index=False)

    if REMOVED:
        with pd.ExcelWriter(f'{BACKUP}/Editorial_removed.xlsx', engine='openpyxl') as xl:
            CH.to_excel(xl, sheet_name='Change log', index=False)
            for tab, items in REMOVED.items():
                sheet = tab.replace('Table ', '')[:31]
                r0 = 0
                pd.DataFrame([[f'{tab}: material removed by the editorial pass'],
                              ['Kept unedited for the record; see Change log for the reason.'],
                              ['']]).to_excel(xl, sheet_name=sheet, index=False, header=False)
                r0 = 3
                for label, frame in items:
                    pd.DataFrame([[label]]).to_excel(
                        xl, sheet_name=sheet, index=False, header=False, startrow=r0)
                    frame.to_excel(xl, sheet_name=sheet, index=False, startrow=r0 + 1)
                    r0 += len(frame) + 3

    print(f'\nwrote {XLSX}')
    print(f'wrote {BACKUP}/editorial_change_log.tsv ({len(CH)} changes)')
    print(f'wrote {BACKUP}/Editorial_removed.xlsx ({len(REMOVED)} tables with removals)')
    print(f'wrote {BACKUP}/build_metadata.tsv')
    if untouched:
        print(f'\nNO EDITORIAL ENTRY YET ({len(untouched)}): '
              f'{", ".join(t.replace("Table ", "") for t in untouched)}')
        print('These carry through with the global header and Contents changes only.')


if __name__ == '__main__':
    main()
