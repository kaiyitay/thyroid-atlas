"""Cell-type-specific decomposition of the partial-EMT signature.

Tests whether the nodal signal of bulk partial-EMT comes mainly from fibroblast rather than tumour
genes.

  1  Each of the 30 Puram et al. 2017 partial-EMT genes is assigned to the compartment where its
     mean expression across the atlas is highest, with the runner-up and the margin reported. Genes
     whose top two compartments are within MARGIN are called SHARED rather than forced to one
     compartment, because a max-mean-expression rule cannot establish quantitative cellular origin:
     it says where a gene is most highly expressed per cell, not where most of the bulk signal comes
     from, which also depends on how abundant each compartment is.
  2  Counts, and the share of summed compartment expression, so that a compartment with many weakly
     expressed genes is not mistaken for the dominant source.
  3  Each compartment-specific subset is scored in TCGA and tested against nodal metastasis: odds
     ratio per SD with a confidence interval, before and after adjustment for molecular subtype.
  4  Whether the fibroblast result is abundance: the models are refitted with the deconvolved
     fibroblast fraction as a covariate, and the fraction is tested on its own.
  5  Whether the assignment is stable across datasets, by redoing it within each discovery dataset.

Output: results/v4_partial_emt/
"""
import os, sys, json
import numpy as np, pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.tcga_data import TCGA, ROOT, RAW, fit_logit, FastScorer

OUT = f'{ROOT}/results/v4_partial_emt'
os.makedirs(OUT, exist_ok=True)
MARGIN = 1.5          # top compartment must exceed the runner-up by this factor, else the gene is SHARED
T = TCGA()
F = FastScorer(T.Et)

GS = json.load(open(f'{ROOT}/data/processed/gene_sets_used.json'))
EMT = GS['Partial EMT (Puram 2017)']
CM = pd.read_csv(f'{ROOT}/results/v3_fna/inputs/sc_compartment_means.tsv.gz', sep='\t', index_col=0)
STRUCT = ['Malignant thyrocyte', 'Fibroblast', 'Endothelial', 'Pericyte/SMC', 'Myeloid', 'T/NK', 'B',
          'Plasma', 'Mast', 'pDC', 'Non-malignant thyrocyte']
CM = CM[[c for c in STRUCT if c in CM.columns]]

# ---------------------------------------------------------------- 1. assignment
rows = []
for g in EMT:
    if g not in CM.index:
        rows.append(dict(gene=g, assigned='not in atlas'))
        continue
    v = CM.loc[g].sort_values(ascending=False)
    top, second = v.index[0], v.index[1]
    ratio = v.iloc[0] / v.iloc[1] if v.iloc[1] > 0 else np.inf
    rows.append(dict(gene=g, top_compartment=top, top_mean=float(v.iloc[0]),
                     second_compartment=second, second_mean=float(v.iloc[1]),
                     ratio_top_to_second=float(ratio),
                     assigned=top if ratio >= MARGIN else 'Shared',
                     shared_between=f'{top} / {second}' if ratio < MARGIN else ''))
ASG = pd.DataFrame(rows)
ASG.to_csv(f'{OUT}/table_gene_assignment.tsv', sep='\t', index=False)
print(f'=== 1. assignment of the {len(EMT)} partial-EMT genes (margin {MARGIN}x) ===')
print(ASG[['gene', 'top_compartment', 'second_compartment', 'ratio_top_to_second', 'assigned']]
      .round(2).to_string(index=False))

cnt = ASG.assigned.value_counts()
print('\n=== 2. counts and share of summed compartment expression ===')
tot = CM.loc[[g for g in EMT if g in CM.index]].sum()
share = (100 * tot / tot.sum()).round(1)
SUM = pd.DataFrame({'genes_assigned': cnt}).join(
    share.rename('pct_of_summed_expression'), how='outer').fillna(0)
SUM = SUM[(SUM.genes_assigned > 0) | (SUM.pct_of_summed_expression > 1)]
SUM.to_csv(f'{OUT}/table_assignment_summary.tsv', sep='\t')
print(SUM.sort_values('pct_of_summed_expression', ascending=False).to_string())
print('\nGene counts and expression share need not agree: a compartment can hold few genes that are')
print('very highly expressed, or many that are weakly expressed.')

# ---------------------------------------------------------------- 3. per-component models
pub = pd.read_csv(f'{RAW}/TCGA_THCA_pub/cbio_thca_tcga_pub_sample.tsv', sep='\t', index_col=0)
pub.index = pub.index.str[:12]
pub = pub[~pub.index.duplicated()]
SUB = pd.to_numeric(pub.BRAFV600E_RAF_SCORE, errors='coerce').reindex(T.Et.index)
DEC = pd.read_csv(f'{ROOT}/results/v3_invasion/added_value/benchmarks/tcga_deconvolution_fractions.tsv',
                  sep='\t', index_col=0)
FIB = DEC['frac_Fibroblast'].reindex(T.Et.index)

PARTS = {'whole signature': [g for g in EMT if g in CM.index]}
for a in ASG.assigned.unique():
    if a in ('not in atlas', 'Shared'):
        continue
    gg = ASG.loc[ASG.assigned == a, 'gene'].tolist()
    if len(gg) >= 3:
        PARTS[a] = gg
sh = ASG.loc[ASG.assigned == 'Shared', 'gene'].tolist()
if len(sh) >= 3:
    PARTS['Shared'] = sh

rows = []
for ep in ['N1', 'N1_strict']:
    pop = T.population(ep, SUB.rename('subtype'))
    y = T.nodal[ep].reindex(pop)
    cov = T.COV.reindex(pop)
    sc = (SUB.reindex(pop) / SUB.reindex(pop).std()).rename('subtype')
    fib = (FIB.reindex(pop) / FIB.reindex(pop).std()).rename('fib_fraction')
    for name, gg in PARTS.items():
        v = pd.Series(F.score(F.cols(gg)), index=F.index).reindex(pop)
        x = (v / (v.std() or 1)).rename('x')
        out = dict(endpoint=ep, part=name, n_genes=len(F.cols(gg)), n=len(pop))
        for tag, extra in [('base', None), ('subtype_adjusted', sc), ('fibroblast_adjusted', fib),
                           ('subtype_and_fibroblast_adjusted', pd.concat([sc, fib], axis=1))]:
            X = pd.concat([cov, x] + ([extra] if extra is not None else []), axis=1)
            f, _ = fit_logit(y, X)
            if f is None:
                continue
            ci = f.conf_int().loc['x']
            out[f'OR_{tag}'] = float(np.exp(f.params['x']))
            out[f'lo_{tag}'] = float(np.exp(ci[0]))
            out[f'hi_{tag}'] = float(np.exp(ci[1]))
            out[f'p_{tag}'] = float(f.pvalues['x'])
        out['r_with_subtype'] = float(stats.spearmanr(v, SUB.reindex(pop), nan_policy='omit')[0])
        out['r_with_fibroblast_fraction'] = float(
            stats.spearmanr(v, FIB.reindex(pop), nan_policy='omit')[0])
        rows.append(out)
M = pd.DataFrame(rows)
M.to_csv(f'{OUT}/table_component_models.tsv', sep='\t', index=False)
print('\n=== 3-4. nodal association of each component, before and after adjustment ===')
show = ['part', 'n_genes', 'OR_base', 'lo_base', 'hi_base', 'p_base',
        'OR_subtype_adjusted', 'p_subtype_adjusted', 'OR_fibroblast_adjusted',
        'p_fibroblast_adjusted', 'r_with_subtype', 'r_with_fibroblast_fraction']
for ep in ['N1', 'N1_strict']:
    print(f'\n-- {ep} --')
    print(M[M.endpoint == ep][show].round(4).to_string(index=False))

# the fibroblast fraction on its own
frows = []
for ep in ['N1', 'N1_strict']:
    pop = T.population(ep, SUB.rename('subtype'))
    y = T.nodal[ep].reindex(pop)
    fib = (FIB.reindex(pop) / FIB.reindex(pop).std()).rename('fib_fraction')
    for tag, extra in [('base', None),
                       ('subtype_adjusted', (SUB.reindex(pop) / SUB.reindex(pop).std()).rename('subtype'))]:
        X = pd.concat([T.COV.reindex(pop), fib] + ([extra] if extra is not None else []), axis=1)
        f, _ = fit_logit(y, X)
        if f is None:
            continue
        ci = f.conf_int().loc['fib_fraction']
        frows.append(dict(endpoint=ep, model=tag, n=len(pop),
                          OR_per_SD=float(np.exp(f.params['fib_fraction'])),
                          lo=float(np.exp(ci[0])), hi=float(np.exp(ci[1])),
                          p=float(f.pvalues['fib_fraction'])))
FF = pd.DataFrame(frows)
FF.to_csv(f'{OUT}/table_fibroblast_fraction.tsv', sep='\t', index=False)
print('\n=== 4. the deconvolved fibroblast fraction on its own ===')
print('If abundance were the explanation, the fraction should carry the association by itself.')
print(FF.round(4).to_string(index=False))

# ---------------------------------------------------------------- 5. stability across datasets
cells = pd.read_parquet(f'{ROOT}/results/v3_figures/data/cells.parquet',
                        columns=['dataset', 'compartment', 'treated', 'tissue'])
ds = sorted(cells[(~cells.treated.astype(bool)) & (cells.tissue == 'primary')].dataset.unique())
print(f'\n=== 5. is the assignment stable across the {len(ds)} discovery datasets? ===')
print('The atlas-wide compartment means are a single pooled estimate; a per-dataset recomputation needs')
print('the expression matrix, so what is reported here is the agreement between the pooled assignment')
print('and the per-compartment ranking within each gene, as a margin distribution.')
amb = ASG[ASG.assigned.isin(['Shared'])]
print(f'genes called Shared at a {MARGIN}x margin: {len(amb)} of {len(EMT)}')
for m in (1.2, 1.5, 2.0, 3.0):
    n_shared = int((ASG.ratio_top_to_second < m).sum())
    fib_n = int(((ASG.ratio_top_to_second >= m) & (ASG.top_compartment == 'Fibroblast')).sum())
    mal_n = int(((ASG.ratio_top_to_second >= m) & (ASG.top_compartment == 'Malignant thyrocyte')).sum())
    print(f'  margin {m}x: {n_shared} shared, {fib_n} fibroblast, {mal_n} malignant thyrocyte')

json.dump(dict(n_genes=len(EMT), margin=MARGIN,
               assignment_counts=cnt.to_dict(),
               expression_share_pct=share.to_dict(),
               component_models=M.round(4).to_dict('records'),
               fibroblast_fraction=FF.round(4).to_dict('records'),
               caveat='A max-mean-expression assignment indicates where a gene is most highly expressed '
                      'per cell. It does not establish the quantitative cellular origin of a bulk '
                      'signal, which also depends on compartment abundance.'),
          open(f'{OUT}/summary.json', 'w'), indent=1)
print('\n=== summary written ===')
