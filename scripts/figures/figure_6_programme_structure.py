"""Fig. 6 - Correlated multi-compartment programmes behind the subtype axis, and what they add.

Panels a and b show that the subtype axis is not one programme but two differently oriented modules
spanning compartments. Panel c takes the TME states' coupling to the subtype score before and after
adjustment for purity and overall malignant programme score. Panel d places the layers on a nested
model ladder, and panel e shows how the module count of a and b was chosen.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from figures.figure_style import *

CO, LD = f'{ROOT}/results/v4_coordination', f'{ROOT}/results/v4_ladder'
EP = 'N1_strict'
MOD = pd.read_csv(f'{CO}/table_covariation_modules.tsv', sep='\t')
SELK = pd.read_csv(f'{ROOT}/results/v5_coordination/table_module_count_selection.tsv', sep='\t')
TME = pd.read_csv(f'{CO}/table_tme_partial_correlations.tsv', sep='\t')
LAD = pd.read_csv(f'{LD}/table_model_ladder.tsv', sep='\t')
LAD = LAD[LAD.endpoint == EP]
# Panel f shows the out-of-bag patient bootstrap, not the spread across cross-validation repeats. The
# repeat spread measures sensitivity to how the data were split and is about five times too narrow to
# stand for uncertainty in the estimate; quoting it would make the ladder look far more precise than
# the 279 patients support, and would contradict the Results, which report the bootstrap.
# v5_ladder_nested, not v5_ladder: the earlier run tuned the ridge penalty once on all 279 patients
# and fitted the PCs and imputation medians on the whole population. Everything here is fitted inside
# the training patients, with the inner tuning split grouped on patient so bootstrap duplicates
# cannot straddle a fold.
OOB = pd.read_csv(f'{ROOT}/results/v5_ladder_nested/table_ladder_with_oob.tsv', sep='\t')
OOB = OOB[OOB.endpoint == EP].set_index('model')
INC = pd.read_csv(f'{ROOT}/results/v5_ladder_nested/table_increments_patient_bootstrap.tsv', sep='\t')
INC = INC[INC.endpoint == EP]

GCOL = {'Immune': '#2e86c1', 'Stromal': '#7e5109', 'Endothelial': '#c71585',
        'Malignant': '#c0392b'}

H = 106
fig = newfig(H)
L = 14

# ============================================================ a. co-variation modules
ax = ax_mm(fig, L, 9, 44, 32)
letter(fig, 'a', L - 11, 4)
M = MOD.sort_values('rho_with_subtype')
yy = np.arange(len(M))
cols = ['#c0392b' if r.malignant / r.n_states > 0.5 else '#5d6d7e' for _, r in M.iterrows()]
ax.barh(yy, M.rho_with_subtype, height=0.6, color=cols, lw=0)
ax.axvline(0, color='k', lw=0.6)
for i, (_, r) in enumerate(M.iterrows()):
    inside = r.rho_with_subtype < 0
    ax.text(r.rho_with_subtype + (0.03 if inside else -0.03), i, f'{int(r.n_states)}',
            va='center', ha='left' if inside else 'right', fontsize=6.4,
            color='w' if abs(r.rho_with_subtype) > 0.3 else GREY_TXT)
ax.set_yticks(yy)
ax.set_yticklabels([f'Module {int(m)}' for m in M.module])
ax.set_ylim(-0.7, len(M) - 0.3)
ax.set_xlim(-0.82, 0.58)
ax.set_xlabel('Module score vs subtype (ρ)')
clean(ax)
source('a', M[['module', 'n_states', 'malignant', 'stromal', 'immune', 'endothelial',
               'mean_within_module_r', 'rho_with_subtype', 'p']],
       'Co-variation modules of the 103 state scores across TCGA patients, and each module score '
       'correlated with the subtype score. Red marks modules that are mostly malignant states.')

# ============================================================ b. module composition
X = L + 44 + 14
ax = ax_mm(fig, X, 9, 34, 32)
letter(fig, 'b', X - 11, 4)
parts = ['malignant', 'stromal', 'immune', 'endothelial']
pc = {'malignant': COMP_COL['Malignant thyrocyte'], 'stromal': COMP_COL['Fibroblast'],
      'immune': COMP_COL['T/NK'], 'endothelial': COMP_COL['Endothelial']}
left = np.zeros(len(M))
for p in parts:
    frac = 100 * M[p].values / M.n_states.values
    ax.barh(yy, frac, left=left, height=0.6, color=pc[p], lw=0,
            label=p.capitalize() if p != 'malignant' else 'Malignant')
    left += frac
ax.set_yticks(yy)
ax.set_yticklabels([])
ax.set_ylim(-0.7, len(M) - 0.3)
ax.set_xlim(0, 100)
ax.set_xlabel('Composition (%)')
ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=6.4,
          handletextpad=0.3, columnspacing=0.7, handlelength=0.9)
clean(ax)
source('b', M[['module', 'n_states', 'malignant', 'stromal', 'immune', 'endothelial']],
       'Compartment composition of each co-variation module.')

# ============================================================ c. TME coupling survives adjustment
X2 = X + 34 + 16
ax = ax_mm(fig, X2, 9, 44, 32)
letter(fig, 'c', X2 - 11, 4)
TT = TME[TME.group.isin(GCOL)].dropna(subset=['rho_raw', 'rho_adj_both'])
for g, d in TT.groupby('group'):
    ax.scatter(d.rho_raw, d.rho_adj_both, s=6, lw=0, color=GCOL[g], alpha=0.85, label=g, zorder=3)
ax.plot([-1, 1], [-1, 1], color=GREY_TXT, lw=0.5, ls=(0, (3, 2)), zorder=0)
ax.axhline(0, color=GREY_TXT, lw=0.4, zorder=0)
ax.axvline(0, color=GREY_TXT, lw=0.4, zorder=0)
for t in (-0.2, 0.2):
    ax.axhline(t, color=GREY_TXT, lw=0.4, ls=(0, (1, 2)), zorder=0)
n_ret = int((TT.rho_adj_both.abs() >= 0.2).sum())
ax.text(0.03, 0.03, f'{n_ret} of {len(TT)} keep |ρ| ≥ 0.2', transform=ax.transAxes, fontsize=6.4,
        va='bottom')
ax.set_xlim(-0.82, 0.62); ax.set_ylim(-0.82, 0.62)
ax.set_xlabel('State vs subtype (ρ)')
ax.set_ylabel('Adjusted for purity and\nmalignant programme')
ax.legend(loc='upper left', bbox_to_anchor=(-0.02, 1.2), ncol=3, fontsize=6.4, handletextpad=0.2,
          columnspacing=0.6, markerscale=0.9)
clean(ax)
source('c', TT[['state', 'label', 'compartment', 'group', 'rho_raw', 'rho_adj_purity',
                'rho_adj_malignant', 'rho_adj_both']],
       'Non-malignant state-subtype correlation before and after adjustment for tumour purity and the '
       'overall malignant programme score.')

# ============================================================ d. information ladder
TOP = 58
X4 = 44
ax = ax_mm(fig, X4, TOP, 58, 34)
letter(fig, 'd', L - 11, TOP - 5)
LA = LAD.sort_values('model')
LA = LA[LA.model.isin(OOB.index)]
yy = np.arange(len(LA))[::-1]
oa = OOB.oob_AUROC.reindex(LA.model).values
olo = OOB.oob_lo95.reindex(LA.model).values
ohi = OOB.oob_hi95.reindex(LA.model).values
ax.barh(yy, oa, height=0.6, color='#5d6d7e', lw=0)
ax.errorbar(oa, yy, xerr=np.vstack([oa - olo, ohi - oa]),
            fmt='none', ecolor='k', elinewidth=0.6, capsize=1.4, capthick=0.6)
LABS = {'1. clinical': 'Clinical', '2. + BRAF V600E': '+ BRAF V600E mutation',
        '3. + subtype score': '+ subtype score', '4. + state signatures': '+ 103 state signatures',
        '5. + subtype and signatures': '+ subtype and signatures'}
ax.set_yticks(yy)
ax.set_yticklabels([LABS.get(m, m) for m in LA.model], fontsize=6.4)
ax.set_ylim(-0.6, len(LA) - 0.4)
ax.set_xlim(0.5, 0.90)
ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9])
ax.set_xlabel('Out-of-bag AUROC\n(patient bootstrap 95% CI)')   # the bar is oob_AUROC, not cv_AUROC
prev = dict(zip(LA.model.tolist()[1:], LA.model.tolist()[:-1]))
for i, (m, h) in zip(yy, zip(LA.model, ohi)):
    inc = INC[(INC.added == m) & (INC.over == prev.get(m, ''))]
    if len(inc):
        r = inc.iloc[0]
        star = '' if (r.oob_lo95 < 0 < r.oob_hi95) else ' *'
        ax.text(h + 0.008, i, f'{r.oob_delta_AUROC:+.3f}{star}', va='center', fontsize=6.0,
                color=GREY_TXT)
clean(ax)
source('d', OOB.reindex(LA.model).reset_index()[['model', 'n_predictors', 'n', 'n_pos',
                                                   'cv_AUROC', 'oob_AUROC', 'oob_lo95', 'oob_hi95']],
       'Nested cross-validated discrimination up the model ladder, with 95% confidence intervals '
            'from an out-of-bag patient bootstrap (patients resampled with replacement). The AUROC '
            'increment each layer adds over the previous rung is printed at the right; * marks an '
            'increment whose bootstrap interval excludes zero. Increments are differences, not ratios of '
            'information.')

# ============================================================ e. how the module count was chosen
# Panel a reports two modules because two is what the correlation matrix supports. This panel is the
# evidence, and it is deliberately blind to the subtype axis: both criteria are computed on the state
# correlation structure alone, so the module-subtype correlations in a cannot be circular.
X5 = 134
ax = ax_mm(fig, X5, TOP, 34, 34)
letter(fig, 'e', X5 - 13, TOP - 5)
K = SELK.sort_values('k')
ax.plot(K.k, K.silhouette, '-o', color='#2e86c1', lw=0.9, ms=2.4, label='Silhouette width')
ax.plot(K.k, K.min_cluster_jaccard, '-s', color='#c0392b', lw=0.9, ms=2.4,
        label='Lowest module stability')
ax.axhline(0.75, color=GREY_TXT, lw=0.5, ls=(0, (1, 2)), zorder=0)
kbest = int(K.loc[K.admissible.astype(bool), 'k'].min()) if K.admissible.any() else int(K.k.iloc[0])
ax.axvline(kbest, color='k', lw=0.6, zorder=0)
ax.scatter([kbest], [float(K.set_index('k').silhouette[kbest])], s=16, facecolor='none',
           edgecolor='k', lw=0.7, zorder=5)
ax.set_xticks([2, 4, 6, 8, 10, 12])
ax.set_xlim(1.5, 12.5); ax.set_ylim(0.25, 0.95)
ax.set_xlabel('Modules (k)')
ax.set_ylabel('Criterion value')
ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=1, fontsize=6.0,
          handletextpad=0.3, labelspacing=0.2, borderpad=0.0, borderaxespad=0.0)
clean(ax)
source('e', K[['k', 'silhouette', 'median_ARI', 'PAC', 'min_cluster_jaccard',
               'mean_cluster_jaccard', 'smallest_module', 'module_sizes', 'admissible']],
       'Selection of the module count. Silhouette width of the average-linkage partition on the '
       '1 - Spearman distance, and the lowest Hennig clusterwise Jaccard across the modules at that '
       'k under 1,000 patient bootstraps; dotted line, the 0.75 stability requirement; vertical line, '
       'the selected k. Both criteria use the state correlation structure only, never the subtype '
       'score.')

save(fig, 'Fig6_interpretation')
