#!/usr/bin/env python3
"""Collect the per-figure Source Data into the two workbooks that are submitted.

Each figure script writes its own `source_data/SourceData_<figure>.xlsx` as it draws, one tab per
panel; that is how the numbers stay tied to the code that plotted them.  This gathers them into
what a reader downloads:

    Source_Data.xlsx                  every analysable panel of Figs. 1-7 and Supp. Figs. 1-13
    Source_Data_UMAP_coordinates.xlsx the three panels that are per-cell coordinates

The split is by size, not by importance.  Three panels hold one row per cell - Fig. 1b,c
(221,761), Fig. 2b (70,386) and Supp. Fig. 6a-e (317,754) - and together they are about 30 MB,
which makes a single workbook slow to open and awkward to upload.  Everything a reader checks a
number against is in the first file, at a few megabytes.

Nothing is recomputed: every tab is copied from the per-figure workbook the figure script wrote.

    python3 scripts/supplementary_tables/source_data_workbook.py
"""
import os
import re

import pandas as pd
from openpyxl.styles import Alignment, Font

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = f'{ROOT}/results/v3_figures/source_data'
OUT = f'{ROOT}/results/v3_figures'

ORDER = [f'Fig{i}' for i in range(1, 8)] + [f'SuppFig{i}' for i in range(1, 14)]
# panels that are one row per cell; they go to the companion workbook
COORDS = {'Fig1b-c', 'Fig2b', 'SuppFig6a', 'SuppFig6b', 'SuppFig6c', 'SuppFig6d', 'SuppFig6e'}

HEAD = ('Source Data', 'One worksheet per figure panel, in figure order. Each opens with the '
        'figure and panel it belongs to and a description of what the columns are, then the '
        'values as plotted. Panel labels match the published figures. Statistical tables that '
        'support the text rather than a panel are in the Supplementary Tables workbook, not here.')
HEAD_C = ('Source Data - UMAP coordinates', 'The three panels whose source data is one row per '
          'cell, held separately because of their size. Columns are the embedding coordinates as '
          'plotted and the labels that colour them.')


def collect():
    """{panel tab: (figure, description, frame)} across every per-figure workbook, in figure order."""
    out = {}
    for fig in ORDER:
        path = f'{SRC}/SourceData_{fig}.xlsx'
        if not os.path.exists(path):
            print(f'  missing {os.path.basename(path)}')
            continue
        raw = pd.read_excel(path, sheet_name=None, header=None)
        for tab, d in raw.items():
            if tab == 'Contents':
                continue
            desc = next((str(d.iloc[i, 0]) for i in range(3)
                         if isinstance(d.iloc[i, 0], str) and len(str(d.iloc[i, 0])) > 40), '')
            body = d.iloc[3:].reset_index(drop=True)
            body.columns = [str(x) for x in body.iloc[0]]
            out[tab] = (fig, re.sub(r'\s+', ' ', desc).strip(),
                        body.iloc[1:].reset_index(drop=True).dropna(axis=1, how='all'))
    return out


# what the summary tab counts, for each panel held in the companion workbook
SUMMARY_BY = {'Fig1b-c': ['compartment', 'population_with_inferred_thyrocyte_split'],
              'Fig2b': ['plotted_as', 'state_label'],
              'SuppFig6a': ['population'], 'SuppFig6b': ['population'],
              'SuppFig6c': ['population'], 'SuppFig6d': ['population'],
              'SuppFig6e': ['population']}


def summarise(tab, frame):
    """A per-panel count of the points plotted, for a panel whose coordinates live elsewhere.

    The coordinates themselves are not a number a reader checks; the composition they draw is.
    This counts rows of the same frame by the columns that colour the panel - no value is
    recomputed - so every panel of every figure has a worksheet here."""
    by = [c for c in SUMMARY_BY[tab] if c in frame.columns]
    g = frame.groupby(by, dropna=False, observed=True).size().reset_index(name='cells_plotted')
    g['percent_of_panel'] = (100 * g.cells_plotted / len(frame)).round(2)
    return g.sort_values('cells_plotted', ascending=False).reset_index(drop=True)


def write(path, panels, head):
    contents = []
    with pd.ExcelWriter(path, engine='openpyxl') as xl:
        pd.DataFrame().to_excel(xl, sheet_name='Contents', index=False)
        for tab, (fig, desc, frame) in panels.items():
            label = re.sub(r'^(Supp)?Fig(\d+)', lambda m: f'{"Supplementary " if m.group(1) else ""}'
                           f'Fig. {m.group(2)}', tab)
            pd.DataFrame([[label], [desc], ['']]).to_excel(
                xl, sheet_name=tab, index=False, header=False)
            frame.to_excel(xl, sheet_name=tab, index=False, startrow=3)
            contents.append((tab, label, len(frame), len(frame.columns), desc))
        ws = xl.book['Contents']
        ws.cell(1, 1, head[0])
        ws.cell(2, 1, head[1])
        for j, h in enumerate(['Worksheet', 'Figure and panel', 'Rows', 'Columns', 'Contents'],
                              start=1):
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
                sh.freeze_panes = 'A5'
                sh.column_dimensions['A'].width = 16
                sh.column_dimensions['B'].width = 26
                sh.column_dimensions['E'].width = 110
            else:
                sh.merge_cells(start_row=2, start_column=1, end_row=2,
                               end_column=min(max(sh.max_column, 1), 10))
                sh.row_dimensions[2].height = 45
                sh.freeze_panes = 'A5'
    mb = os.path.getsize(path) / 1e6
    print(f'wrote {os.path.basename(path)}: {len(panels)} panels, {mb:.1f} MB')
    return contents


def main():
    panels = collect()
    main_p, coord_p = {}, {}
    for k, (fig, desc, frame) in panels.items():
        if k in COORDS:
            coord_p[k] = (fig, desc, frame)
            main_p[k] = (fig, f'{desc} Counts of the points plotted, by the labels that colour the '
                         f'panel; the {len(frame):,} per-cell coordinates are in '
                         f'Source_Data_UMAP_coordinates.xlsx.', summarise(k, frame))
        else:
            main_p[k] = (fig, desc, frame)
    main_p = {k: main_p[k] for k in panels}
    print(f'{len(panels)} panel tabs across {len(ORDER)} figures')
    a = write(f'{OUT}/Source_Data.xlsx', main_p, HEAD)
    b = write(f'{OUT}/Source_Data_UMAP_coordinates.xlsx', coord_p, HEAD_C)
    pd.DataFrame(a + b, columns=['worksheet', 'figure_panel', 'rows', 'columns', 'contents']
                 ).to_csv(f'{OUT}/source_data/source_data_index.tsv', sep='\t', index=False)
    missing = [f for f in ORDER if not any(v[0] == f for v in panels.values())]
    print('every figure represented' if not missing else f'MISSING: {missing}')


if __name__ == '__main__':
    main()
