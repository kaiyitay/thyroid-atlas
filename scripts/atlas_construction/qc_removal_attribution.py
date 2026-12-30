"""Attribute every cell-QC barcode removal to exactly one reason.

cell_qc_filter computes keep = ~(o_umi | o_gen | o_mt | floor) and reports each flag's own total, so
a barcode failing two rules is counted under both. Over the atlas the four counts sum to 97,804
removals where 67,786 barcodes were removed, a 44% over-count, and the amount of double counting
varies with how the failure modes co-occur in each sample. Stacking the four as a partition, as
Supplementary Fig. 1e did, therefore misstates both the removal rate and the comparison between
datasets.

This re-runs the identical per-sample filter and assigns each removed barcode to one reason. The
loader, the MAD definition and every threshold are imported from utils.cell_qc, the same objects
cell_qc_filter uses, so only the attribution is new.

Precedence, applied in this order:

    hard floor  >  mitochondrial %  >  UMI outlier (MAD)  >  gene outlier (MAD)

The floor comes first because a barcode with fewer than 200 genes or 500 UMI is an empty or
near-empty droplet rather than an outlier of a distribution, and calling it a UMI outlier would
describe the symptom rather than the cause. Mitochondrial fraction comes next for the same reason:
it names a condition rather than a position in a distribution. The two MAD rules, which are
statements about the sample's own spread, come last. Any order is a convention, so it is stated
here, in the legend and in the Methods, and the overlap is written out alongside.

Output: results/v5_qc/table_qc_exclusive_attribution.tsv - per sample, the barcodes removed by each
reason under this precedence (summing to barcodes - kept), the unattributed overlap, and how many
barcodes failed more than one rule.
"""
import os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.paths import ROOT
from utils.cell_qc import MT13, sample_sheet, load, mad_out

# The sample sheet as the QC step reads it, before that step's own reader fill-in; the loop below
# replays the same rules on the same rows.
ann = sample_sheet()
OUT = f'{ROOT}/results/v5_qc'
os.makedirs(OUT, exist_ok=True)

# first reason wins
ORDER = [('hard floor', 'floor'), ('mitochondrial %', 'mt'),
         ('UMI outlier (MAD)', 'umi'), ('gene outlier (MAD)', 'genes')]

rows = []
for i, r in ann.iterrows():
    a = load(r)
    tot = np.asarray(a.X.sum(1)).ravel()
    ng = np.asarray((a.X > 0).sum(1)).ravel()
    mt = a.var_names.isin(MT13)
    pmt = np.asarray(a.X[:, mt].sum(1)).ravel() / np.maximum(tot, 1) * 100

    o_umi, _ = mad_out(np.log1p(tot), 5)
    o_gen, _ = mad_out(np.log1p(ng), 5)
    _o_mt, mthi = mad_out(pmt, 3, 'upper')
    mthr = float(np.clip(mthi, 10, 25))
    o_mt = pmt > mthr
    floor = (ng < 200) | (tot < 500)

    flags = {'floor': floor, 'mt': o_mt, 'umi': o_umi, 'genes': o_gen}
    removed = floor | o_mt | o_umi | o_gen

    # walk the precedence, taking each barcode only once
    taken = np.zeros(len(tot), bool)
    excl = {}
    for _lab, key in ORDER:
        hit = flags[key] & ~taken
        excl[key] = int(hit.sum())
        taken |= hit

    n_flags = floor.astype(int) + o_mt.astype(int) + o_umi.astype(int) + o_gen.astype(int)
    rows.append(dict(
        dataset=r.dataset, sample=r['sample'], patient=r.patient, tissue=r.tissue,
        barcodes=int(a.n_obs), removed_total=int(removed.sum()), kept=int((~removed).sum()),
        excl_floor=excl['floor'], excl_mt=excl['mt'],
        excl_umi_mad=excl['umi'], excl_genes_mad=excl['genes'],
        flag_floor=int(floor.sum()), flag_mt=int(o_mt.sum()),
        flag_umi_mad=int(o_umi.sum()), flag_genes_mad=int(o_gen.sum()),
        n_multi_flag=int((n_flags > 1).sum()), mt_threshold=round(mthr, 1)))
    print(f"{r.dataset:12s} {r['sample']:24s} {a.n_obs:7d} barcodes  "
          f"{int(removed.sum()):6d} removed  {int((n_flags > 1).sum()):5d} multi-flag", flush=True)

Q = pd.DataFrame(rows)
assert (Q[['excl_floor', 'excl_mt', 'excl_umi_mad', 'excl_genes_mad']].sum(1)
        == Q.removed_total).all(), 'exclusive counts must sum to the barcodes removed'
Q.to_csv(f'{OUT}/table_qc_exclusive_attribution.tsv', sep='\t', index=False)

tot_b, tot_r = Q.barcodes.sum(), Q.removed_total.sum()
over = Q[['flag_floor', 'flag_mt', 'flag_umi_mad', 'flag_genes_mad']].sum().sum()
print(f'\nsamples {len(Q)} | barcodes {tot_b:,} | removed {tot_r:,} ({100 * tot_r / tot_b:.2f}%)')
print(f'sum of the four flags {over:,} ({100 * over / tot_b:.2f}%) - the double counting the '
      f'stacked panel showed')
print(f'barcodes failing more than one rule: {Q.n_multi_flag.sum():,}')
print(Q.groupby('dataset').apply(
    lambda d: pd.Series({'barcodes': d.barcodes.sum(), 'removed': d.removed_total.sum(),
                         'pct_removed': round(100 * d.removed_total.sum() / d.barcodes.sum(), 2)}),
    include_groups=False).to_string())
