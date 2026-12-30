"""Supplementary Fig. 12 - behaviour of the fine-needle aspirate retention filter.

Panels a-c are the threshold and bootstrap behaviour of the filter: the retention waterfall, the
threshold sweep and the bootstrap. Fig. 7a shows the classification they produce.

Panels d and e are the two axis criteria themselves - the technical background axis and blood
admixture - so they sit beside the ladder in a, where the technical axis is the binding step. The
earlier criteria (detection, coherence against an expression-matched null, and the sample-size-
matched tissue comparison) are summarised by panel a and are not drawn separately.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from figures.figure_style import *

FN = f'{ROOT}/results/v4_fna'
ST = pd.read_csv(f'{FN}/table_retention_filter_steps.tsv', sep='\t')
TH = pd.read_csv(f'{FN}/table_threshold_sensitivity.tsv', sep='\t')
BO = pd.read_csv(f'{FN}/table_bootstrap_retention.tsv', sep='\t', index_col=0)
RT = pd.read_csv(f'{ROOT}/results/v3_fna/retention/table_signature_retention.tsv', sep='\t')
RT = RT[RT.tier == 'state']

H = 132
fig = newfig(H)
L = 14

# ============================================================ a. where states are lost
ax = ax_mm(fig, L + 8, 14, 46, 38)   # narrowed: the last drop label ran into panel b
letter(fig, 'a', 0, 8)
S = ST.copy()
LABS = {'states considered': 'All states',
        'genes not well detected in aspirates': 'Detection',
        'coordination lost, or absent in tissue': 'Coordination',
        'follows the technical background axis': 'Technical axis',
        'follows the blood axis': 'Blood axis'}
SHORT = ['All states', 'Detection', 'Coordination', 'Technical axis', 'Blood axis']
S['lab'] = SHORT[:len(S)] if len(S) <= len(SHORT) else [LABS.get(c, c) for c in S.criterion]
xx = np.arange(len(S))
ax.step(np.append(xx, xx[-1] + 1) - 0.5, np.append(S.n_remaining, S.n_remaining.iloc[-1]),
        where='post', color='k', lw=0.9)
ax.fill_between(np.append(xx, xx[-1] + 1) - 0.5,
                np.append(S.n_remaining, S.n_remaining.iloc[-1]), step='post',
                color='#aed6f1', alpha=0.55, lw=0)
# The audit asked for the sequence itself, 103 -> 101 -> 85 -> 64 -> 57: the drops alone left the
# reader to subtract, and the last of them (-7) sat on top of panel b.
for i, r in S.iterrows():
    if r.n_failing:
        ax.annotate(f'−{int(r.n_failing)}', xy=(i, r.n_remaining),
                    xytext=(i - 0.30 if i == len(S) - 1 else i, r.n_remaining + 10),
                    ha='right' if i == len(S) - 1 else 'center', fontsize=6.4, color='#c0392b',
                    arrowprops=dict(arrowstyle='-', lw=0.5, color='#c0392b'))
    ax.text(i, r.n_remaining - 5, f'{int(r.n_remaining)}', ha='center', va='top', fontsize=6.4,
            fontweight='bold')
ax.set_xticks(xx)
ax.set_xticklabels(S.lab, rotation=25, ha='right', fontsize=6.4)
ax.set_ylabel('States remaining')
ax.set_ylim(0, 126)
ax.set_xlim(-0.5, len(S) - 0.5)
clean(ax)
source('a', S[['criterion', 'n_failing', 'n_remaining']],
       'Successive retention criteria applied to the 103 state signatures in 20 bulk aspirates. '
       'Detection removes two states; the technical-axis criterion is the binding one.')

# ============================================================ b. threshold dependence
X = L + 48 + 22
ax = ax_mm(fig, X, 10, 38, 32)
letter(fig, 'b', X - 14, 8)
T2 = TH.copy()
T2['x'] = range(len(T2))
ax.plot(T2.x, T2.n_retained, '-o', color='#1a9e77', ms=3.2, lw=0.9, label='All states')
ax.plot(T2.x, T2.n_malignant_retained, '-s', color=COMP_COL['Malignant thyrocyte'], ms=3.0, lw=0.9,
        label='Malignant')
main = T2[np.isclose(pd.to_numeric(T2.threshold, errors='coerce'), 0.6)]
if len(main):
    ax.scatter(main.x, main.n_retained, s=42, facecolor='none', edgecolor='k', lw=0.7, zorder=5)
    ax.annotate('As reported', xy=(float(main.x.iloc[0]), float(main.n_retained.iloc[0])),
                xytext=(float(main.x.iloc[0]) + 0.15, 26), ha='left', fontsize=6.4,
                arrowprops=dict(arrowstyle='-', lw=0.5))
ax.set_xticks(T2.x)
ax.set_xticklabels(['No axis\nfiltering' if float(t) > 1 else str(t) for t in T2.threshold],
                   fontsize=6.6)   # 1.01 read as a correlation above 1
ax.set_xlabel('Axis-correlation threshold (|ρ|)')
ax.set_ylabel('States retained')
ax.set_ylim(0, 112)
ax.legend(loc='upper left', fontsize=6.4, handletextpad=0.4)
clean(ax)
source('b', TH, 'States retained as the technical- and blood-axis correlation cut is varied; the '
                'rightmost point applies no axis filter.')

# ============================================================ c. bootstrap stability
X2 = X + 38 + 20
ax = ax_mm(fig, X2, 10, 38, 32)
letter(fig, 'c', X2 - 14, 8)
B = BO.dropna(subset=['bootstrap_pass_frequency'])
for passes, col, lab in [(True, '#1a9e77', 'Passes technical-axis criterion'),
                         (False, '#d95f02', 'Fails it')]:
    v = B.bootstrap_pass_frequency[B.passes_axis_filter_in_main == passes]
    ax.hist(v, bins=np.linspace(0, 1, 21), color=col, alpha=0.75, lw=0, label=f'{lab} (n={len(v)})')
for t in (0.2, 0.8):
    ax.axvline(t, color='k', lw=0.6, ls=(0, (3, 2)))
unstable = int(((B.bootstrap_pass_frequency > 0.2) & (B.bootstrap_pass_frequency < 0.8)).sum())
ax.text(0.30, 0.74, f'{unstable} of {len(B)}\nunstable', transform=ax.transAxes, ha='center',
        va='top', fontsize=6.4, color=GREY_TXT)
ax.set_xlabel('Bootstrap pass frequency')
ax.set_ylabel('States')
ax.legend(loc='upper left', bbox_to_anchor=(-0.03, 1.02), fontsize=6.0, handletextpad=0.4,
          labelspacing=0.2)
clean(ax)
source('c', B.reset_index()[['index', 'compartment', 'r_tech_FNA', 'FNA_readout',
                             'passes_axis_filter_in_main', 'bootstrap_pass_frequency']]
       .rename(columns={'index': 'state'}),
       'Frequency with which each state passes the binding technical-axis criterion over 1,000 '
       'bootstrap resamples of the 20 aspirates, with the axis re-estimated in each resample.')


# ============================================================ d, e. the two axis criteria themselves
DY = 74
for k, (xc, yc, xl, yl, ttl) in enumerate([
        ('r_tech_FNA', 'excess_FNA', 'Correlation with the FNA technical axis',
         'Co-expression excess in aspirates', 'Technical background axis'),
        ('r_hb_FNA', 'blood_gene_frac', 'Correlation with the haemoglobin score',
         'Fraction of genes expressed in blood', 'Blood admixture')]):
    x0 = 18 + k * 76
    ax = ax_mm(fig, x0, DY, 44, 34)
    letter(fig, 'de'[k], x0 - 14, DY - 6)
    ax.scatter(RT[xc], RT[yc], s=7, c=RT.FNA_readout.map(READ_COL), lw=0.2, edgecolor='w')
    if xc == 'r_tech_FNA':
        for t_ in (-0.6, 0.6):
            ax.axvline(t_, color='k', lw=0.5, ls=(0, (3, 2)))
    ax.set_xlabel(xl); ax.set_ylabel(yl)
    text_mm(fig, x0 + 22, DY - 2.5, ttl, ha='center', fontweight='bold')
    clean(ax)
lgx = ax_mm(fig, 18, DY + 46, 120, 6); lgx.axis('off')
lgx.legend(handles=[Line2D([], [], marker='o', ls='', color=READ_COL[c], ms=3.6, label=READ_LAB[c])
                    for c in READ_COL],
           loc='upper left', bbox_to_anchor=(0, 1), ncol=3, frameon=False, fontsize=6.6,
           handletextpad=0.4, columnspacing=1.4)
source('d', RT[['signature', 'FNA_readout', 'r_tech_FNA', 'excess_FNA', 'r_hb_FNA',
                'blood_gene_frac']] if 'signature' in RT.columns else
       RT[['FNA_readout', 'r_tech_FNA', 'excess_FNA', 'r_hb_FNA', 'blood_gene_frac']],
       'The two axis criteria for each state. d, co-expression excess in aspirates against '
       'correlation with the technical background axis; dashed lines are the |rho| = 0.6 cut, the '
       'binding criterion in a. e, fraction of signature genes expressed in blood against '
       'correlation with the haemoglobin score.')

save(fig, 'FigS12_fna_retention', sub='supp')
print(f'states plotted {len(RT)} | H {H}')
