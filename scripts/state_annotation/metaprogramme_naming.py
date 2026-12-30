"""Name the seven malignant meta-programmes from published gene sets, by test.

The names the manuscript first used were written by reading each gene list, with no record of what
was tested. All seven are derived here by one procedure, and every test behind them is written out.

How the programmes are made (atlas_construction/derive_cell_states.py, unchanged here): NMF is run
on each sample's malignant thyrocytes alone, at several factorisations, so no step sees more than
one sample and integration cannot create a programme. A programme is kept if it recurs within its
sample (>= 35 of its top 50 genes shared with a programme at another k) and across samples (>= 10
shared with a programme of a different sample); within-sample redundancy is removed. Survivors are
clustered greedily, seeding on the programme with the most >= 10-gene overlaps and admitting the
programme sharing the most genes until none shares 10; a cluster of >= 3 programmes becomes a
meta-programme carrying the 50 most frequent genes of its members. Nine meet that bar and seven also
clear the project-wide recurrence rule of >= 3 patients.

Naming:
  enrichment  each meta-programme's 50 genes against every MSigDB hallmark set and every pan-cancer
              meta-programme of Gavish et al., by hypergeometric test over the genes the atlas
              detects, BH-corrected across all tests of that programme. No hand-made list is
              tested: sets withdrawn in the gene-set audit cannot support a name.
  rule        among sets reaching FDR < 0.05, a programme is named for the one covering the largest
              share of the smaller of the two gene lists, provided that share reaches COVER_MIN;
              ties go to the smaller P. Significance alone does not name something: a 200-gene
              hallmark set can reach FDR < 0.05 on seven genes. A programme with no set clearing
              COVER_MIN keeps a descriptive name built from its three most frequent genes. Where the
              leading set names a tissue or histotype the programme is NOT named for it - enrichment
              places a programme among published programmes, it does not establish a histotype or a
              cell of origin.

Output: results/v5_states/table_mp_enrichment.tsv  every test, for all seven
        results/v5_states/table_mp_names.tsv       the name, its basis and the rule that gave it
"""
import os, json
import numpy as np, pandas as pd
from scipy.stats import hypergeom
from statsmodels.stats.multitest import multipletests

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
OUT = f'{ROOT}/results/v5_states'
STA = f'{ROOT}/results/v3_states'
COVER_MIN = 0.25   # the overlap must cover at least a quarter of the SMALLER of the two sets.
                   # Taking the smaller one makes the measure symmetric and stops a 200-gene
                   # hallmark set from naming a programme on a handful of genes.
FDR_MAX = 0.05
MIN_PATIENTS = 3           # the project-wide recurrence rule, as in figure_2_malignant_states

# A published set whose name states a tissue, a histotype or a cell of origin cannot give this
# programme its name: the overlap says the programme resembles that set, not that the cells are of
# that type. Listed here so the exclusion is explicit rather than applied by eye.
TISSUE_NAMED = ('Epithelial Senescence', 'Myogenesis', 'Spermatogenesis', 'Pancreas Beta Cells',
                'Adipogenesis', 'Alveolar', 'Hemoglobin')


def load_sets():
    HM = json.load(open(f'{ROOT}/data/raw/annotations/MSigDB_Hallmark_2020.json'))
    sets = {f'Hallmark {k}': list(v) for k, v in HM.items()}
    GX = pd.read_excel(f'{ROOT}/data/raw/Gavish2023_MPs/41586_2023_6130_MOESM6_ESM.xlsx',
                       sheet_name='Cancer MPs')
    for c in GX.columns:
        sets[f'Gavish {c.strip()}'] = [x for x in GX[c].dropna().astype(str)]
    # the published curated sets, and only those: the five the gene-set audit classed as published
    # lists reproduced from their source. Gavish's pan-cancer collection carries no thyroid
    # programme, so without these a thyroid-differentiation programme could not be named at all.
    GS = json.load(open(f'{ROOT}/data/processed/gene_sets_used.json'))
    for k in ('Thyroid differentiation (TDS)', 'Thyroxine biosynthesis (Reactome)',
              'Partial EMT (Puram 2017)', 'T cell-inflamed GEP (Ayers 2017)', 'TLS chemokines (12)'):
        if k in GS:
            sets[f'Published {k}'] = list(GS[k])
    return sets


def programmes():
    MPg = json.load(open(f'{STA}/malignant_metaprogrammes.json'))
    MPt = pd.read_csv(f'{STA}/table_malignant_metaprogrammes.tsv', sep='\t', index_col=0)
    mps = MPt[MPt.n_patients >= MIN_PATIENTS].index.tolist()
    return MPg, MPt, mps


def atlas_universe():
    import anndata as ad
    A = ad.read_h5ad(f'{ROOT}/data/processed/v3/scrna_atlas_v2.h5ad', backed='r')
    return set(A.var_names)


def enrich(mps, MPg, sets, universe, fdr_scope='per_programme', include_zero=False):
    """Hypergeometric overlap of every programme against every reference set.

    universe     the gene list both sides are restricted to and that N is taken from.
    fdr_scope    per_programme: one BH family per programme, as each name is its own decision.
                 global: one family over every programme x set test.
    include_zero whether sets sharing no gene with the programme enter the BH family. They are
                 tests that were performed and returned P = 1, so including them is the honest
                 family; excluding them, as the first version did, makes BH more liberal."""
    N = len(universe)
    rows = []
    for m in mps:
        g = set(MPg[m]) & universe
        for k, v in sets.items():
            s = set(v) & universe
            k_ = len(g & s)
            if not k_ and not include_zero:
                continue
            rows.append(dict(meta_programme=m, reference_set=k, set_size=len(s),
                             programme_size=len(g), shared_genes=k_,
                             p=float(hypergeom.sf(k_ - 1, N, len(s), len(g))) if k_ else 1.0,
                             shared=', '.join(sorted(g & s))))
    E = pd.DataFrame(rows)
    E['FDR'] = np.nan
    if fdr_scope == 'global':
        E['FDR'] = multipletests(E.p, method='fdr_bh')[1]
    else:
        for m in mps:
            i = E.meta_programme == m
            E.loc[i, 'FDR'] = multipletests(E.loc[i, 'p'], method='fdr_bh')[1]
    E['universe_genes'] = N
    return E.sort_values(['meta_programme', 'p'])


def name_one(E, m, MPg, MPt, cover_min=COVER_MIN, fdr_max=FDR_MAX):
    sub = E[(E.meta_programme == m) & (E.FDR < fdr_max)].copy()
    sub = sub[~sub.reference_set.str.contains('|'.join(TISSUE_NAMED), regex=True)]
    sub['coverage'] = sub.shared_genes / sub[['set_size', 'programme_size']].min(axis=1)
    sub = sub[sub.coverage >= cover_min].sort_values(['coverage', 'p'],
                                                    ascending=[False, True])
    top3 = MPg[m][:3]
    if len(sub):
        r = sub.iloc[0]
        src = r.reference_set
        if src.startswith('Gavish MP'):
            nm = src.split(' ', 2)[2] + f' ({src.split(" ")[1]} of Gavish et al.)'
            sh = src.split(' ', 2)[2] + f' (Gavish {src.split(" ")[1]})'
        elif src.startswith('Hallmark '):
            nm = src[len('Hallmark '):] + ' (MSigDB hallmark)'
            sh = src[len('Hallmark '):].replace('Interferon Gamma Response',
                                                'Interferon-\u03b3 response') + ' (hallmark)'
        else:
            nm = sh = src[len('Published '):]
        basis = (f'{r.reference_set}: {r.shared_genes} of {r.programme_size} programme genes '
                 f'shared with a set of {r.set_size}, covering {r.coverage:.0%} of the smaller '
                 f'list (hypergeometric P = {r.p:.2g}, BH FDR = {r.FDR:.2g} across '
                 f'{int((E.meta_programme == m).sum())} published sets tested)')
        rule = 'named for its leading published set'
        second = sub.iloc[1].reference_set if len(sub) > 1 else ''
    else:
        nm = sh = '/'.join(top3)
        top = E[(E.meta_programme == m) & (E.FDR < fdr_max)].nsmallest(1, 'p')
        best = (f'; the strongest match, {top.iloc[0].reference_set}, shares '
                f'{int(top.iloc[0].shared_genes)} genes with a set of {int(top.iloc[0].set_size)}'
                ) if len(top) else ''
        basis = (f'no published set covers {cover_min:.0%} of the smaller gene list at '
                 f'FDR < {fdr_max}{best}. Named for its three most frequent genes, which '
                 'asserts nothing beyond its content')
        rule = 'descriptive, no published set supports a functional name'
        second = ''
    tested = E[E.meta_programme == m]
    return dict(meta_programme=m, name=nm, short_name=sh, naming_rule=rule, basis=basis,
                runner_up_set=second, top3_genes=', '.join(top3),
                n_sets_tested=int(len(tested)),
                n_sets_significant=int((tested.FDR < fdr_max).sum()),
                n_sets_passing_coverage=len(sub),
                coverage=round(float(sub.iloc[0].coverage), 3) if len(sub) else np.nan,
                n_programmes=int(MPt.loc[m, 'n_programmes']),
                n_patients=int(MPt.loc[m, 'n_patients']),
                n_datasets=int(MPt.loc[m, 'n_datasets']))


def name_all(E, mps, MPg, MPt, cover_min=COVER_MIN, fdr_max=FDR_MAX):
    return pd.DataFrame([name_one(E, m, MPg, MPt, cover_min, fdr_max) for m in mps])


def main():
    MPg, MPt, mps = programmes()
    sets = load_sets()
    E = enrich(mps, MPg, sets, atlas_universe())
    E.to_csv(f'{OUT}/table_mp_enrichment.tsv', sep='\t', index=False)
    NM = name_all(E, mps, MPg, MPt)
    NM.to_csv(f'{OUT}/table_mp_names.tsv', sep='\t', index=False)
    print(NM[['meta_programme', 'name', 'n_sets_significant', 'n_sets_passing_coverage',
              'coverage', 'runner_up_set']].to_string(index=False))
    print()
    for _, r in NM.iterrows():
        print(f"{r['meta_programme']}  {r['name']}\n    {r['basis']}")


if __name__ == '__main__':
    main()
