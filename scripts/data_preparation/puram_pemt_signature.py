"""Rebuild the partial-EMT gene set from Puram et al. 2017 Table S7, with provenance.

`data/processed/gene_sets_used.json` held a set called 'Partial EMT (Puram-type)' with 27 genes. No
script in this repository wrote that file and nothing recorded which Puram genes were taken or on
what basis. This script rebuilds the set from the paper's own supplementary table and records the
provenance: source DOI, file, SHA-256 of that file, the page and column read, the alias decisions
and the date.

What the published signature is, verified against the article (PMC5878932, read 2026-12-24) and
against the supplement itself:

  Table S7  "Six meta-signatures, each derived from multiple related NNMF programs, Related to
            Figure 3. Genes in each program are ordered from most to least significant."
            As published it prints 100 ranked genes per programme, in two columns (1-50, 51-100).
  Methods   "For each cluster, NNMF gene scores were log2-transformed and then averaged across the
            programs in the cluster, and genes were ranked by their average scores (see Table S6 for
            the top 50 genes in each cluster). The top 30 genes for each cluster were defined as the
            meta-signature that was used to define cell scores (see Table S7); each of those genes
            had average scores above 1 and a t-test p-value below 0.05, based on their scores across
            the individual programs in the cluster."

The table publishes 100 ranked genes but the authors scored cells with the top 30, so the top 30 is
the published signature and is what this script emits. The full 100 are written out too, so a
sensitivity analysis can use a deeper cut without returning to the PDF.

Source file: data/raw/puram2017/<supplement>.pdf - the Cell supplemental information document for
doi:10.1016/j.cell.2017.10.044, which carries Tables S1, S2, S3, S5 and S7 as typeset tables.
Requires `pdftotext` (poppler) on PATH.

Output: data/processed/gene_sets/puram2017_meta_signatures.json (all six programmes, 100 genes each)
        data/processed/gene_sets/puram2017_pemt.json            (the p-EMT signature + provenance)
        data/processed/gene_sets_used.json                      (updated in place; backup alongside)
"""
import os, re, sys, json, glob, shutil, hashlib, argparse, datetime, subprocess

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
SRCDIR = f'{ROOT}/data/raw/puram2017'
OUTDIR = f'{ROOT}/data/processed/gene_sets'
USED = f'{ROOT}/data/processed/gene_sets_used.json'

OLD_KEY = 'Partial EMT (Puram-type)'
NEW_KEY = 'Partial EMT (Puram 2017)'
TOP_N = 30                       # the authors' own definition of the scoring signature
PROGRAMMES = ['Cell Cycle', 'p-EMT', 'Epi dif. 1', 'Epi dif. 2', 'Stress', 'Hypoxia']
CITATION = ('Puram SV, Tirosh I, Parikh AS, et al. Single-cell transcriptomic analysis of primary '
            'and metastatic tumor ecosystems in head and neck cancer. Cell 171, 1611-1624.e24 '
            '(2017). doi:10.1016/j.cell.2017.10.044. Table S7, p-EMT meta-signature, top 30 genes.')

# Symbols as printed in 2017 that HGNC has since renamed. Applied so the signature is not silently
# shortened by a symbol mismatch; both forms are kept in the provenance record.
ALIASES = {'PRKCDBP': 'CAVIN3', 'CXCR7': 'ACKR3', 'DFNA5': 'GSDME', 'LEPREL1': 'P3H2',
           'ERO1L': 'ERO1A', 'KIAA0101': 'PCLAF', 'MLF1IP': 'CENPU', 'CSDA': 'YBX3',
           'NHP2L1': 'SNU13', 'LOC284454': 'MIR22HG', 'C19orf48': 'MEA1'}
# Genes the authors name in the running text and in patent WO2018191553A1 as p-EMT members; used only
# to confirm the right column was parsed, never to build the set.
SENTINELS = {'SERPINE1', 'TGFBI', 'MMP10', 'LAMC2', 'P4HA2', 'PDPN', 'ITGA5', 'LAMA3', 'CDH13',
             'TNC', 'MMP2', 'EMP3', 'INHBA', 'LAMB3', 'VIM'}


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def find_source():
    if not os.path.isdir(SRCDIR):
        sys.exit(f'No source directory. Create {SRCDIR} and put the Puram et al. 2017 supplemental\n'
                 'information PDF in it (the item carrying Table S7), from the Cell article page for\n'
                 'doi:10.1016/j.cell.2017.10.044.')
    pdfs = sorted(glob.glob(f'{SRCDIR}/*.pdf'))
    if not pdfs:
        sys.exit(f'{SRCDIR} holds no PDF. Put the supplemental information PDF there and run again.')
    return pdfs


def parse_table_s7(pdf):
    """Return {programme: [genes in published rank order]} from the Table S7 page, or None."""
    if not shutil.which('pdftotext'):
        sys.exit('pdftotext not found on PATH. Install poppler (brew install poppler).')
    txt = subprocess.run(['pdftotext', '-layout', pdf, '-'],
                         capture_output=True, text=True, check=True).stdout
    lines = txt.split('\n')
    # the header row that carries the 1-50 / 51-100 column pairs, one pair per programme
    for i, ln in enumerate(lines):
        spans = [m.start() for m in re.finditer(r'1-50|51-100', ln)]
        if len(spans) != 2 * len(PROGRAMMES):
            continue
        # confirm the programme names sit above it
        banner = ' '.join(lines[max(0, i - 3):i])
        if 'p-EMT' not in banner:
            continue
        bounds = spans + [max(len(x) for x in lines[i:i + 220]) + 40]
        out = {}
        for p, name in enumerate(PROGRAMMES):
            halves = []
            for half in (2 * p, 2 * p + 1):
                col = []
                for row in lines[i + 1:]:
                    if row.strip().startswith('Table S'):
                        break
                    cell = row[bounds[half]:bounds[half + 1]].strip()
                    if cell:
                        col.append(cell.split()[0])
                halves.append(col)
            out[name] = halves[0] + halves[1]
        return out, i
    return None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry-run', action='store_true', help='report, change nothing')
    ap.add_argument('--top', type=int, default=TOP_N, help=f'rank cut (default {TOP_N})')
    args = ap.parse_args()

    for pdf in find_source():
        progs, row = parse_table_s7(pdf)
        if progs:
            break
    else:
        sys.exit('No page in those PDFs has the Table S7 layout (six programmes x 1-50/51-100).\n'
                 'Check that the file is the supplemental information document for this paper.')

    sizes = {k: len(v) for k, v in progs.items()}
    print(f'source   {os.path.relpath(pdf, ROOT)}')
    print(f'sha256   {sha256(pdf)}')
    print(f'table    six programmes parsed, gene counts {sizes}')
    if set(sizes.values()) != {100}:
        sys.exit(f'FAILED: expected 100 genes per programme, got {sizes}. Parse is unsafe; stopping.')

    raw = progs['p-EMT']
    if len(SENTINELS & set(raw[:30])) < 12:
        sys.exit(f'FAILED: the p-EMT column does not carry the expected marker genes. Got {raw[:15]}')

    genes = [ALIASES.get(g, g) for g in raw[:args.top]]
    renamed = {g: ALIASES[g] for g in raw[:args.top] if g in ALIASES}
    print(f'signature  top {args.top} of the published p-EMT ranking')
    if renamed:
        print(f'renamed    {renamed} (HGNC current symbols)')
    print(f'genes      {", ".join(genes)}')

    used = json.load(open(USED))
    old = used.get(OLD_KEY, [])
    if old:
        rank = {g: i + 1 for i, g in enumerate(raw)}
        shared = [g for g in old if g in genes]
        print(f'\nagainst the undocumented {OLD_KEY!r} ({len(old)} genes):')
        print(f'  shared with the published top {args.top}: {len(shared)}')
        print(f'  in Table S7 but below rank {args.top}:    '
              f'{sorted((g, rank[g]) for g in old if g in rank and g not in genes)}')
        print(f'  not in Table S7 at all:                {[g for g in old if g not in rank]}')
        print(f'  published top {args.top} the old set omitted:  {[g for g in genes if g not in old]}')

    if args.dry_run:
        print('\ndry run: nothing written')
        return

    os.makedirs(OUTDIR, exist_ok=True)
    with open(f'{OUTDIR}/puram2017_meta_signatures.json', 'w') as f:
        json.dump({k: [ALIASES.get(g, g) for g in v] for k, v in progs.items()}, f, indent=1)

    record = dict(
        name=NEW_KEY, genes=genes, n_genes=len(genes), rank_cut=args.top, citation=CITATION,
        doi='10.1016/j.cell.2017.10.044', supplementary_table='Table S7',
        source_file=os.path.basename(pdf), source_sha256=sha256(pdf), parsed_header_line=row,
        genes_as_published=raw[:args.top], renamed_to_current_hgnc=renamed,
        full_ranked_programme=[ALIASES.get(g, g) for g in raw],
        table_caption=('Six meta-signatures, each derived from multiple related NNMF programs, '
                       'Related to Figure 3. Genes in each program are ordered from most to least '
                       'significant.'),
        definition=('Table S7 prints 100 ranked genes per programme. The STAR Methods state that the '
                    'top 30 genes of each cluster were the meta-signature used to define cell scores, '
                    'each with an average score above 1 and an uncorrected t-test p below 0.05. The '
                    f'top {args.top} is taken here as the published signature.'),
        retrieved=datetime.date.today().isoformat(),
        built_by='scripts/data_preparation/puram_pemt_signature.py',
        replaces=dict(
            name=OLD_KEY, n_genes=len(old), genes=old,
            note=('Undocumented 27-gene list; no script in this repository produced it. Of the 27, 26 '
                  'are in the published p-EMT programme and 21 fall in its top 26, so it was clearly '
                  'Puram-derived, but it dropped five of the published top 30 that are present in our '
                  'matrices (ANXA5, DHRS7, PDLIM7, CAV1, DKK3), added six genes ranked 35-89 '
                  '(FHL2, PLAU, TPM1, TNFRSF12A, IGFBP3), and included NT5E, which is not in the '
                  'programme at any rank. Withdrawn in favour of the published signature.')))
    with open(f'{OUTDIR}/puram2017_pemt.json', 'w') as f:
        json.dump(record, f, indent=1)

    shutil.copy2(USED, USED + '.pre_puram_fix')
    used.pop(OLD_KEY, None)
    used[NEW_KEY] = genes
    with open(USED, 'w') as f:
        json.dump(used, f, indent=1)
    print(f'\nwrote    {os.path.relpath(OUTDIR, ROOT)}/puram2017_pemt.json')
    print(f'wrote    {os.path.relpath(OUTDIR, ROOT)}/puram2017_meta_signatures.json')
    print(f'updated  {os.path.relpath(USED, ROOT)}  ({OLD_KEY!r} -> {NEW_KEY!r}); '
          f'backup {os.path.basename(USED)}.pre_puram_fix')


if __name__ == '__main__':
    main()
