"""Fig. 5 - Molecular subtype dependence of the nodal-associated cell-state programmes.

Panels a-b establish that the subtype axis is measured correctly and tracks nodal status; c-e are
the evidence that the state associations are subtype-dependent; f asks whether the state-subtype
relationship transfers to independent cohorts.

All panels use the primary configuration: nodal status requiring at least one documented examined
node, and the published TCGA BRAF-RAS score as the subtype measure. The reconstructed score is the
sensitivity analysis and appears in the supplementary figures.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from figures.figure_style import *
from scipy import stats
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.tcga_data import TCGA, RAW

INV, ATT, COR, REP = (f'{ROOT}/results/v3_invasion/brs_validation', f'{ROOT}/results/v4_attenuation',
                      f'{ROOT}/results/v4_correlation', f'{ROOT}/results/v4_replication')
EP, SUBN = 'N1_strict', 'published BRS'

A = pd.read_csv(f'{ATT}/table_attenuation_all_states.tsv', sep='\t')
A = A[(A.endpoint == EP) & (A.subtype_measure == SUBN)].set_index('state') if 'endpoint' in A.columns \
    else A.set_index('state')
BC = pd.read_csv(f'{ATT}/table_attenuation_by_compartment.tsv', sep='\t')
BC = BC[(BC.endpoint == EP) & (BC.subtype_measure == SUBN)]
SUB = pd.read_csv(f'{COR}/table_across_state_by_subset.tsv', sep='\t').set_index('subset')
XC = pd.read_csv(f'{REP}/table_state_subtype_correlation_by_cohort.tsv', sep='\t', index_col=0)
NOD = pd.read_csv(f'{REP}/table_subtype_vs_nodal_by_cohort.tsv', sep='\t')

T = TCGA()
pub = pd.read_csv(f'{RAW}/TCGA_THCA_pub/cbio_thca_tcga_pub_sample.tsv', sep='\t', index_col=0)
pub.index = pub.index.str[:12]
pub = pub[~pub.index.duplicated()]
BRS = pd.to_numeric(pub.BRAFV600E_RAF_SCORE, errors='coerce')

_H = pd.read_csv(f'{ROOT}/results/v5_states/table_population_hierarchy.tsv', sep='\t')
S2P = dict(zip(_H.state, _H.population))
PLIST_ORDER = list(_H.drop_duplicates('population').population)   # the Fig. 3 order

comp_of = lambda k: str(A.compartment.get(k, '')).replace('TNK', 'T/NK')
# Names as in Figs. 2 and 3, with the cluster id kept so a reader can find the state in the tables.
lab_of = lambda k: bio_label(k, S2P, with_id=True)

H = 135
fig = newfig(H)
L, R = 14, 180 - 4
CW = (R - L - 2 * 9) / 3          # three equal columns

# ============================================================ a. subtype score by driver class
ax = ax_mm(fig, L, 9, CW, 30)
letter(fig, 'a', 0, 4)
cls, vals = [], []
grp = {'BRAF V600E': sorted(T.braf), 'RAS hotspot': sorted(T.ras), 'Kinase fusion': sorted(T.fusion)}
grp['Other / none'] = [p for p in BRS.dropna().index
                       if p not in T.braf and p not in T.ras and p not in T.fusion]
COLD = {'BRAF V600E': '#c0392b', 'RAS hotspot': '#2874a6', 'Kinase fusion': '#7e5109',
        'Other / none': '#9a9a9a'}
rows = []
for i, (g, pats) in enumerate(grp.items()):
    v = BRS.reindex(pats).dropna()
    vals.append(v)
    cls.append({'BRAF V600E': 'BRAF\nV600E', 'RAS hotspot': 'RAS\nhotspot',
                'Kinase fusion': 'Kinase\nfusion', 'Other / none': 'Other /\nnone'}[g]
               + f'\n(n={len(v)})')
    x = i + np.clip(np.random.default_rng(i).normal(0, 0.075, len(v)), -0.22, 0.22)
    ax.scatter(x, v, s=1.6, lw=0, color=COLD[g], rasterized=True, alpha=0.75)
    ax.plot([i - 0.3, i + 0.3], [v.median()] * 2, color='k', lw=1.0, solid_capstyle='butt', zorder=5)
    rows += [dict(driver_class=g, patient=p, published_BRS=val) for p, val in v.items()]
ax.axhline(0, color=GREY_TXT, lw=0.5, ls=(0, (3, 2)), zorder=0)
ax.set_xticks(range(len(cls)))
ax.set_xticklabels(cls, fontsize=6.6, linespacing=1.15)
ax.set_xlim(-0.55, len(cls) - 0.45)
ax.set_ylabel('Published BRAF–RAS score')
ax.set_ylim(-1.05, 1.05)
clean(ax)
source('a', pd.DataFrame(rows), 'Published TCGA BRAF-RAS score by driver class; bars are medians.')

# ============================================================ b. nodal prevalence across the spectrum
ax = ax_mm(fig, L + CW + 9, 9, CW, 30)
letter(fig, 'b', L + CW + 9 - 11, 4)
pop = T.population(EP, BRS.rename('subtype'))
y = T.nodal[EP].reindex(pop).astype(float)
s = BRS.reindex(pop)
q = pd.qcut(s, 6, labels=False)
rows = []
for b in range(6):
    m = q == b
    k, n = int(y[m].sum()), int(m.sum())
    lo, hi = stats.beta.ppf([.025, .975], k + .5, n - k + .5)
    rows.append(dict(bin=b + 1, n=n, n_N1=k, prevalence=k / n, lo=lo, hi=hi,
                     median_BRS=float(s[m].median())))
P = pd.DataFrame(rows)
ax.errorbar(P.median_BRS, 100 * P.prevalence, yerr=100 * np.vstack([P.prevalence - P.lo, P.hi - P.prevalence]),
            fmt='o', ms=3.2, mfc='#c0392b', mec='#c0392b', ecolor=GREY_TXT, elinewidth=0.6, capsize=1.6,
            capthick=0.6, lw=0)
b, a_ = np.polyfit(s, y, 1)
xx = np.linspace(s.min(), s.max(), 50)
ax.plot(xx, 100 * (a_ + b * xx), color='k', lw=0.8, zorder=0)
ax.set_xlabel('Published BRAF–RAS score\n(sextile median)')
ax.set_ylabel('pN1 prevalence (%)')
ax.set_ylim(0, 100)
# Computed here, not read from table_subtype_vs_nodal_by_cohort.tsv: that table holds the
# RECONSTRUCTED score in the harmonised 393-patient cohort, a different score in a different
# cohort from the published score plotted here. It is the right source for panel f, not for this.
auroc_b = roc_auc_score(y, -s)
ax.text(0.97, 0.95, f'AUROC {auroc_b:.3f}', transform=ax.transAxes, ha='right', va='top',
        fontsize=7, color=GREY_TXT)
clean(ax)
print(f'Fig. 5b: published BRS vs pN1 in n = {len(s)} ({int(y.sum())} pN1, {int((y == 0).sum())} pN0), '
      f'AUROC {auroc_b:.4f}')
source('b', P.assign(AUROC_published_BRS_for_pN1=round(auroc_b, 4),
                     n_patients_in_panel=len(s), n_pN1_in_panel=int(y.sum())),
       'pN1 prevalence by sextile of the published BRAF-RAS score, with Jeffreys 95% intervals. n '
            'and n_N1 are per sextile; the AUROC is of the published score over these patients.')

# ============================================================ c. the across-state relationship
ax = ax_mm(fig, L + 2 * (CW + 9), 9, CW, 30)
letter(fig, 'c', L + 2 * (CW + 9) - 11, 4)
ok = A.logOR_base.notna() & A.r_state_subtype.notna()
D = A[ok]
ax.axhline(0, color=GREY_TXT, lw=0.5, zorder=0)
ax.axvline(0, color=GREY_TXT, lw=0.5, zorder=0)
for c in ['Malignant thyrocyte', 'T/NK', 'Myeloid', 'B', 'Plasma', 'Fibroblast', 'Pericyte/SMC',
          'Endothelial']:
    m = D.index.map(comp_of) == c
    if m.sum():
        ax.scatter(D.r_state_subtype[m], D.logOR_base[m], s=7, lw=0.25, edgecolor='w',
                   color=COMP_COL.get(c, '#777'), label=COMP_SHORT.get(c, c), zorder=3)
row = SUB.loc['all states']
ax.set_xlabel('State score vs subtype score (ρ)', labelpad=10)
ax.set_ylabel('pN1 log OR per SD')
ax.text(0.03, 0.06, f'ρ = {row.observed:.2f}\n95% CI {row.lo95:.2f} to {row.hi95:.2f}',
        transform=ax.transAxes, fontsize=7, va='bottom')
ax.legend(loc='upper right', bbox_to_anchor=(1.04, 1.1), ncol=2, fontsize=6.2, handletextpad=0.2,
          columnspacing=0.5, markerscale=0.85)
clean(ax)
source('c', D.reset_index()[['state', 'compartment', 'r_state_subtype', 'logOR_base', 'p_base',
                             'FDR_base']],
       'Each of the 103 state signatures: base pN1 log odds ratio against its correlation with the '
       'subtype score. Bootstrap CI resamples patients and recomputes both quantities.')

# ============================================================ d. one forest, no selection
# The 20 states that are significant before adjustment, before and after adjustment for subtype.
# This panel and Supplementary Fig. 11a were exchanged on 28 Dec 2026: the main figure now carries
# the state-level forest and the supplement the 32 TME populations. Fig. 5c is
# already a state-level panel, so the main figure is now at one resolution throughout; the
# population view is the coarser read of the same result and is kept in full in the supplement.
# Nothing is re-analysed by the exchange - both forests come from the files they always came from
# (subtype_attenuation for the states, population_subtype_attenuation for the populations) and no number changes.
TOP = 56
CORDER = ['Malignant thyrocyte', 'T/NK', 'Myeloid', 'B', 'Plasma', 'Fibroblast', 'Endothelial']
S = A[A.FDR_base < 0.05].copy()
S['_c'] = [comp_of(k) for k in S.index]
S['_o'] = [CORDER.index(c) if c in CORDER else 99 for c in S._c]
S = S.sort_values(['_o', 'OR_base'], ascending=[False, True])        # grouped by compartment
DH = 3.4 * len(S)
ax = ax_mm(fig, 58, TOP, 46, DH)
letter(fig, 'd', 0, TOP - 5)
yy = np.arange(len(S))
ax.axvline(1, color=GREY_TXT, lw=0.5, zorder=0)
for i, (k, r) in enumerate(S.iterrows()):
    ax.plot([r.lo_base, r.hi_base], [i + 0.17] * 2, color=COMP_COL.get(comp_of(k), '#777'), lw=0.7,
            solid_capstyle='butt')
    ax.plot([r.lo_adj, r.hi_adj], [i - 0.17] * 2, color=GREY_TXT, lw=0.7, solid_capstyle='butt')
ax.scatter(S.OR_base, yy + 0.17, s=9, lw=0.25, edgecolor='w', zorder=4,
           color=[COMP_COL.get(comp_of(k), '#777') for k in S.index], marker='o')
ax.scatter(S.OR_adj, yy - 0.17, s=9, lw=0.5, zorder=4, facecolor='w', edgecolor=GREY_TXT, marker='D')
ax.set_yticks(yy)
ax.set_yticklabels([lab_of(k) for k in S.index], fontsize=6.4)
swatch_labels(ax, [lab_of(k) for k in S.index],
              [COMP_COL.get(comp_of(k), '#777') for k in S.index], axis='y', size=2.6)
ax.set_ylim(-0.8, len(S) - 0.2)
ax.set_xscale('log'); ax.set_xlim(0.45, 4.2)
ax.set_xticks([0.5, 1, 2, 4]); ax.set_xticklabels(['0.5', '1', '2', '4']); ax.minorticks_off()
ax.set_xlabel('pN1 odds ratio per SD (95% CI)')
ax.legend(handles=[Line2D([], [], marker='o', ls='', ms=3.0, mfc='#555', mec='w', mew=0.25,
                          label='Base model'),
                   Line2D([], [], marker='D', ls='', ms=2.8, mfc='w', mec=GREY_TXT, mew=0.5,
                          label='Subtype-adjusted')],
          loc='lower right', bbox_to_anchor=(1.03, 1.005), ncol=2, fontsize=6.4, columnspacing=0.8)
clean(ax)
source('d', S.reset_index()[['state', 'compartment', 'OR_base', 'lo_base', 'hi_base', 'p_base',
                             'FDR_base', 'OR_adj', 'lo_adj', 'hi_adj', 'p_adj', 'FDR_adj',
                             'relative_attenuation_pct']],
       'The %d cellular states significant at FDR < 0.05 in the base model, before and after '
       'adjustment for the subtype score, on the identical patients. One BH family over the 103 '
       'states. No state remains significant after adjustment.' % len(S))

# ============================================================ e. does state-subtype transfer?
ax = ax_mm(fig, 124, TOP, 44, 44)
letter(fig, 'e', 108, TOP - 5)
cols = {'GSE60542': '#1a9e77', 'GSE153659': '#d95f02'}
rows = []
for coh, col in cols.items():
    m = XC[['TCGA', coh]].dropna()
    ax.scatter(m.TCGA, m[coh], s=5, lw=0, color=col, alpha=0.8,
               label=f'{coh} (ρ={stats.spearmanr(m.TCGA, m[coh])[0]:.2f})', zorder=3)
    rows += [dict(cohort=coh, state=k, rho_TCGA=a, rho_external=b)
             for k, a, b in zip(m.index, m.TCGA, m[coh])]
lim = 1.02
ax.plot([-lim, lim], [-lim, lim], color=GREY_TXT, lw=0.5, ls=(0, (3, 2)), zorder=0)
ax.axhline(0, color=GREY_TXT, lw=0.4, zorder=0)
ax.axvline(0, color=GREY_TXT, lw=0.4, zorder=0)
ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
ax.set_xlabel('State vs subtype in TCGA (ρ)')
ax.set_ylabel('In external cohort (ρ)')
ax.set_aspect('equal')
ax.legend(loc='upper left', bbox_to_anchor=(0.015, 0.995), fontsize=6.2, handletextpad=0.2,
          labelspacing=0.15, markerscale=0.9)
clean(ax)
source('e', pd.DataFrame(rows),
       'State-subtype Spearman correlation in TCGA against the same correlation computed in each '
       'external cohort with a fixed projected subtype score.')

save(fig, 'Fig5_subtype')
