"""Supplementary Fig. 10 - nodal associations under stage, site and a stricter N0 arm.

The covariate ladder is shown for the primary endpoint and for the two stricter nodal definitions
that require 3 or 6 examined nodes in the N0 arm.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from figures.figure_style import *

A = pd.read_csv(f'{ROOT}/results/v5_ascertainment/table_attenuation_by_endpoint_and_covariates.tsv', sep='\t')
A['comp'] = A.compartment.replace({'TNK': 'T/NK'})
A['col'] = A.comp.map(COMP_COL).fillna('#777777')
EPS = [('N1_strict', 'Primary analysis'), ('N1', 'Any pN0'),
       ('N1_ge3', 'N1, \u2265 3 nodes examined'), ('N1_ge6', 'N1, \u2265 6 nodes examined')]
SETS = [('v4 covariates', 'Base model'), ('+ pT stage', '+ pT stage'),
        ('+ pT stage + tissue source site', '+ pT stage + site')]
BASE = 'v4 covariates'

H = 120
fig = newfig(H)
# ---- a: base vs each extended model, for the primary endpoint
letter(fig, 'a', 0, 0)
for j, (cs, cl) in enumerate(SETS[1:]):
    x0 = 12 + j * 58
    b = A[(A.endpoint == 'N1_strict') & (A.covariate_set == BASE)].set_index('state')
    e = A[(A.endpoint == 'N1_strict') & (A.covariate_set == cs)].set_index('state').reindex(b.index)
    ax = ax_mm(fig, x0, 5, 44, 44)
    sig = b.FDR_base < 0.05
    xb, ye = np.log2(b.OR_base), np.log2(e.OR_base)
    ax.scatter(xb[~sig], ye[~sig], facecolor='w', edgecolor='#b0b0b0', s=6, lw=0.45, zorder=2)
    ax.scatter(xb[sig], ye[sig], c=b.col[sig], s=10, lw=0, zorder=3)
    lim = [min(xb.min(), ye.min()) - 0.07, max(xb.max(), ye.max()) + 0.07]
    ax.plot(lim, lim, color='#9a9a9a', lw=0.5, ls=(0, (2, 2)), zorder=0)
    ax.axhline(0, color='#d8d8d8', lw=0.4, zorder=0); ax.axvline(0, color='#d8d8d8', lw=0.4, zorder=0)
    # No slope, intercept or per-state ratio is printed: a least-squares slope across states is not
    # an attenuation. The panel answers whether the significant states stay significant, and says
    # only that.
    kept = int((e.FDR_base[sig] < 0.05).sum())
    ax.text(0.03, 0.97, f'{kept}/{int(sig.sum())} remain at FDR < 0.05',
            transform=ax.transAxes, va='top', fontsize=6.3)
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel('log$_2$ OR, base model'); ax.set_ylabel(f'log$_2$ OR, {cl}')   # not .lower(): it turned pT into pt
    text_mm(fig, x0 + 22, 2.5, cl, ha='center', fontweight='bold')
source('a', A[A.endpoint == 'N1_strict'][['state', 'compartment', 'covariate_set', 'n', 'n_pos',
                                          'OR_base', 'p_base', 'FDR_base']],
       'Nodal odds ratio per SD for each of the 103 cellular states under the primary endpoint, '
            'before and after adding pT stage, and pT stage with tissue-source site. Site is read from '
            'characters 6-7 of the TCGA barcode and collapsed to the six sites contributing at least 20 '
            'patients, the remainder pooled as "other". Filled points, FDR < 0.05 in the base model.')

# ---- b: how many stay significant, by endpoint and covariate set
letter(fig, 'b', 0, 58)
ax = ax_mm(fig, 42, 64, 52, 40); clean(ax)
w = 0.26
for j, (cs, cl) in enumerate(SETS):
    v = [int((A[(A.endpoint == ep) & (A.covariate_set == cs)].FDR_base < 0.05).sum()) for ep, _ in EPS]
    ax.barh(np.arange(len(EPS)) + (j - 1) * w, v, height=w * 0.88,
            color=['#2c3e50', '#5d8aa8', '#aac7d8'][j], lw=0, label=cl, zorder=2)
    for i, val in enumerate(v):
        ax.text(val + 0.8, i + (j - 1) * w, str(val), va='center', fontsize=6.3)
ax.set_yticks(range(len(EPS))); ax.set_yticklabels([l for _e, l in EPS])
ax.set_ylim(len(EPS) - 0.5, -0.5); ax.tick_params(axis='y', length=0)
N_STATE = A[(A.endpoint == 'N1_strict') & (A.covariate_set == BASE)].state.nunique()
ax.set_xlabel(f'Cellular states at FDR < 0.05 (of {N_STATE})')
ax.legend(loc='upper left', bbox_to_anchor=(1.26, 1.0), borderaxespad=0, handlelength=1.1,
          handletextpad=0.4, borderpad=0.3, frameon=False)
nn = {ep: int(A[A.endpoint == ep].n.max()) for ep, _ in EPS}
for i, (ep, _l) in enumerate(EPS):
    text_mm(fig, 96, 64 + 40 * (i + 0.5) / len(EPS), f'n = {nn[ep]}', va='center', fontsize=6.3, color=GREY_TXT)
source('b', A.groupby(['endpoint', 'covariate_set']).agg(
    n=('n', 'max'), n_positive=('n_pos', 'max'),
    states_FDR_lt_0_05=('FDR_base', lambda s: int((s < 0.05).sum()))).reset_index(),
    f'Cellular states associated with nodal metastasis at FDR < 0.05 under each nodal definition '
            f'and covariate set. Requiring 6 examined nodes in the N0 arm leaves {nn["N1_ge6"]} patients '
            f'and {int((A[(A.endpoint == "N1_ge6") & (A.covariate_set == BASE)].FDR_base < 0.05).sum())} '
            f'significant states.')
save(fig, 'FigS10_covariate_robustness', sub='supp')
print('H', H)
