"""Fig. 7 - Detection of tumour-associated transcriptional programmes in preoperative aspirates.

Three questions, one panel each: which atlas signatures can be measured in
a bulk aspirate, whether a molecular relationship established in tissue is preserved there, and
whether the malignant programmes separate aspirates that sampled a cancer from benign nodules. The
retention filter's own behaviour is robustness rather than finding, and is in Supplementary Fig. 12.

Exploratory throughout. These aspirates carry no nodal outcome, so nothing here speaks to the
associations of Figs. 4 and 5; retention and discrimination are estimated in the same aspirates.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from figures.figure_style import *
from matplotlib.patches import Patch

FN, FS_ = f'{ROOT}/results/v4_fna', f'{ROOT}/results/v4_fna_subtype'
ST = pd.read_csv(f'{FN}/table_retention_filter_steps.tsv', sep='\t')
CL = pd.read_csv(f'{FN}/table_state_classification.tsv', sep='\t')
AU = pd.read_csv(f'{FN}/table_malignant_state_auroc.tsv', sep='\t')
MS = pd.read_csv(f'{FN}/table_malignant_state_scores.tsv', sep='\t')
PS = pd.read_csv(f'{FS_}/table_per_sample_scores.tsv', sep='\t')
CK = pd.read_csv(f'{FS_}/table_construct_check.tsv', sep='\t')

H = 144
fig = newfig(H)
NRET = int(ST.n_remaining.iloc[-1])
MAL_COL, BEN_COL = '#c0392b', '#2980b9'

# ============================================================ a. what can be measured
TOP = 14
ax = ax_mm(fig, 26, TOP, 46, 36)
letter(fig, 'a', 0, TOP - 8)
text_mm(fig, 14, TOP - 5.0,
        f'{NRET} of {len(CL)} cellular signatures met measurability\ncriteria in fine-needle aspirates',
        ha='left', va='bottom', fontsize=7.2, linespacing=1.35)
CL['comp'] = CL.compartment.replace({'TNK': 'T/NK'})
ORD = list(READ_COL)
piv = (CL.groupby(['comp', 'FNA_readout']).size().unstack(fill_value=0)
       .reindex(columns=ORD, fill_value=0))
piv = piv.loc[piv.sum(1).sort_values().index]
yy = np.arange(len(piv))
left = np.zeros(len(piv))
for c in ORD:
    ax.barh(yy, piv[c], left=left, height=0.64, color=READ_COL[c], lw=0, label=READ_LAB[c])
    left += piv[c].values
ax.set_yticks(yy)
ax.set_yticklabels([COMP_SHORT.get(c, c) for c in piv.index], fontsize=6.8)
ax.set_ylim(-0.7, len(piv) - 0.3)
ax.set_xlim(0, 27)
ax.set_xlabel(f'Cellular states (n = {len(CL)})')
clean(ax)
# legend outside the bars, where it cannot sit on top of them
lgx = ax_mm(fig, 14, TOP + 47, 64, 14); lgx.axis('off')
lgx.legend(handles=[Patch(facecolor=READ_COL[c], label=READ_LAB[c]) for c in ORD],
           loc='upper left', ncol=2, fontsize=6.4, handlelength=0.9, handleheight=0.85,
           labelspacing=0.4, columnspacing=1.0, borderaxespad=0, frameon=False)
source('a', CL[['signature', 'comp', 'FNA_readout', 'detection', 'coordination', 'coh_FNA',
                'null_FNA', 'r_tech_FNA', 'r_hb_FNA']],
       f'Every one of the {len(CL)} atlas state signatures classified by whether it can be read out '
       f'of a bulk aspirate, broken down by compartment. {NRET} are retained.')

# ============================================================ b. the relationship itself
TOP2 = TOP
for n_, (coh, lab, col) in enumerate([('TCGA', 'Resected tissue (TCGA)', '#5d6d7e'),
                                      ('FNA', 'Fine-needle aspirates', '#1a9e77')]):
    X0 = 100 + n_ * 44
    ax = ax_mm(fig, X0, TOP2, 34, 36)
    if n_ == 0:
        letter(fig, 'b', 86, TOP2 - 8)
    D = PS[PS.cohort == coh]
    r = CK[CK.cohort == coh]
    rho, nn = float(r.spearman_BRS_vs_TDS.iloc[0]), int(r.n.iloc[0])
    ax.scatter(D.BRS, D.TDS, s=5 if coh == 'TCGA' else 14, c=col, lw=0,
               alpha=0.45 if coh == 'TCGA' else 0.95, zorder=3)
    sl, ic = np.polyfit(D.BRS, D.TDS, 1)
    xs = np.linspace(D.BRS.min(), D.BRS.max(), 10)
    ax.plot(xs, sl * xs + ic, color='k', lw=0.8, zorder=4)
    ax.axhline(0, color='#c8c8c8', lw=0.4, zorder=0); ax.axvline(0, color='#c8c8c8', lw=0.4, zorder=0)
    ax.set_xlabel('BRAF–RAS score')
    if n_ == 0:
        ax.set_ylabel('Thyroid differentiation score')
    ax.set_title(f'{lab}\nρ = {rho:.2f}, n = {nn}', fontsize=6.8, pad=2.5)
    clean(ax)
source('b', PS, 'Per-sample projected BRAF-RAS and thyroid differentiation scores in TCGA tissue and in the '
            '20 aspirates. Line, least-squares fit; rho, Spearman.')

# ============================================================ c. signature by signature
TOP3 = 82
AU = AU.sort_values('AUROC_sampled_vs_benign')
RH, BY = 3.3, TOP3
BH = len(AU) * RH
XLAB, XAX, WAX, XAUC, XRET = 58.0, 60, 58, 122.0, 136.0
ax = ax_mm(fig, XAX, BY, WAX, BH)
letter(fig, 'c', 0, BY - 11)
ax.set_ylim(BH, 0)
rng = np.random.default_rng(0)
for n_, (_, r) in enumerate(AU.iterrows()):
    yv = (n_ + 0.5) * RH
    d = MS[MS.signature == r.signature]
    for g, col in (('benign', BEN_COL), ('sampled', MAL_COL)):
        v = d[d.group == g].score.values
        ax.scatter(v, yv + rng.uniform(-0.7, 0.7, len(v)), s=5.5, c=col, lw=0, alpha=0.9, zorder=3)
    text_mm(fig, XLAB, BY + yv, mal_name(r.signature), ha='right', va='center', fontsize=6.2)
    text_mm(fig, XAUC, BY + yv, f'{r.AUROC_sampled_vs_benign:.2f}', ha='left', va='center',
            fontsize=6.2, color='k' if r.AUROC_sampled_vs_benign >= 0.8 else GREY_TXT)
    if r.retained:
        text_mm(fig, XRET, BY + yv, '\u2022', ha='center', va='center', fontsize=8,
                color='#1a9e77')
text_mm(fig, XAUC, BY - 1.6, 'AUROC', ha='left', va='baseline', fontsize=6.4, color=GREY_TXT)
text_mm(fig, XRET, BY - 1.6, 'Ret.', ha='center', va='baseline', fontsize=6.4, color=GREY_TXT)
ax.axvline(0, color='#c8c8c8', lw=0.4, zorder=0)
ax.set_yticks([])
for sp in ('top', 'right', 'left'): ax.spines[sp].set_visible(False)
ax.set_xlabel('Signature score in aspirate (z)')
# legend on its own axes, clear of the AUROC column
lgc = ax_mm(fig, 16, BY - 10, 110, 6); lgc.axis('off')
# The two group sizes are counted from the scored aspirates themselves.
_n = MS.drop_duplicates('sample').group.value_counts()
lgc.legend(handles=[Line2D([], [], marker='o', ls='', ms=3.2, mfc=MAL_COL, mec='none',
                           label=f'Aspirate sampled a cancer (n = {int(_n["sampled"])})'),
                    Line2D([], [], marker='o', ls='', ms=3.2, mfc=BEN_COL, mec='none',
                           label=f'Benign nodule (n = {int(_n["benign"])})'),
                    Line2D([], [], marker='o', ls='', ms=3.2, mfc='#1a9e77', mec='none',
                           label='Retained in aspirates')],
           loc='upper left', ncol=3, fontsize=6.6, handletextpad=0.3, columnspacing=1.6,
           borderaxespad=0, frameon=False)
source('c', AU.merge(MS.groupby('signature').score.describe()[['mean', 'std']],
                     left_on='signature', right_index=True, how='left'),
       f'Every malignant state signature scored in the {int(_n["sampled"]) + int(_n["benign"])} '
            f'aspirates that either sampled a cancer (n = {int(_n["sampled"])}) or came from a benign '
            f'nodule (n = {int(_n["benign"])}), with the AUROC separating the two. Retention and '
            'discrimination are estimated in the same aspirates, so these are not validated classifier '
            'estimates.')

save(fig, 'Fig7_fna')
print(f'retained {NRET}/{len(CL)} | malignant states {len(AU)} | H {H}')
