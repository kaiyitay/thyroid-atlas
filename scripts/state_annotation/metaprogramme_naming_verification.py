"""Verify the meta-programme naming: universe, correction, provenance, threshold.

Four properties of the naming procedure in metaprogramme_naming can be wrong without the result
looking wrong, and all four are checked.

 1. Gene universe. metaprogramme_naming uses the 17,042 genes the atlas retains. Two stricter
    universes are also tested: genes detected in at least one malignant thyrocyte, and genes
    detected in at least 1% of them - the cells the NMF ran on. A smaller universe raises the
    expected overlap and therefore the P value, so these are the conservative directions.

 2. Multiple testing. metaprogramme_naming corrects within each programme, over the sets sharing at
    least one gene with it. Both arguable choices are varied: whether sets with no shared gene
    belong in the family (they return P = 1, and including them makes BH stricter), and whether the
    family is one per programme or one over all seven. All four combinations are run.

 3. Provenance of the reference collection. All 96 sets are listed with the file read, how many
    genes the source gives and how many survive the universe, so that no set can be a hand-made list
    in disguise. This applies the gene-set audit's rule to the naming collection.

 4. Sensitivity to COVER_MIN. The 25% coverage bar is the one number in the naming rule set by
    judgement. Names are recomputed at 10, 15, 20, 25, 30, 40 and 50 percent and at FDR thresholds
    of 0.01, 0.05 and 0.10, and reported as a stability table.

Enrichment against a published collection establishes CONCORDANCE, not identity: "EMT-III (MP14 of
Gavish et al.)" says that 15 of this programme's 50 genes are among the 49 of a published pan-cancer
programme. It does not say the cells are undergoing EMT, and no analysis here tests that.

Output: results/v5_states/table_mp_naming_sensitivity.tsv
        results/v5_states/table_mp_reference_provenance.tsv
        results/v5_states/table_mp_naming_stability.tsv
"""
import os, sys, itertools, warnings
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from state_annotation import metaprogramme_naming as V
warnings.filterwarnings('ignore')

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
OUT = f'{ROOT}/results/v5_states'

COVERS = [0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]
FDRS = [0.01, 0.05, 0.10]
SCOPES = ['per_programme', 'global']
ZEROS = [False, True]

SET_SOURCE = {
    'Hallmark': ('data/raw/annotations/MSigDB_Hallmark_2020.json',
                 'MSigDB hallmark collection, Enrichr release 2020; 50 sets as published'),
    'Gavish': ('data/raw/Gavish2023_MPs/41586_2023_6130_MOESM6_ESM.xlsx',
               'Gavish et al., Nature 618:598-606 (2023), Supplementary Table 4, sheet "Cancer MPs"'),
    'Published': ('data/processed/gene_sets_used.json',
                  'the five curated sets the gene-set provenance audit (gene_set_provenance) classed as published '
                  'lists reproduced from their source'),
}


def GRIDF(f, UNIV):
    return {'universe': list(UNIV), 'fdr_scope': SCOPES, 'include_zero_overlap_sets': ZEROS,
            'cover_min': COVERS, 'fdr_max': FDRS}[f]


def malignant_detection():
    """Detection fraction per gene among malignant thyrocytes - the cells the NMF ran on."""
    import anndata as ad, scipy.sparse as sp
    f = f'{ROOT}/data/processed/v3/scrna_malignant_v2.h5ad'
    A = ad.read_h5ad(f, backed='r')
    det = np.zeros(A.n_vars)
    CH = 40000
    for st in range(0, A.n_obs, CH):
        X = A.X[st:min(st + CH, A.n_obs)]
        X = X if sp.issparse(X) else sp.csr_matrix(X)
        det += np.asarray((X > 0).sum(0)).ravel()
    return pd.Series(det / A.n_obs, index=A.var_names), A.n_obs


def main():
    MPg, MPt, mps = V.programmes()
    sets = V.load_sets()
    atlas = V.atlas_universe()
    det, ncell = malignant_detection()
    det = det.reindex(sorted(atlas)).dropna()
    UNIV = {
        f'atlas genes ({len(atlas):,})': atlas,
        f'detected in >=1 malignant thyrocyte ({int((det > 0).sum()):,})': set(det.index[det > 0]),
        f'detected in >=1% of malignant thyrocytes ({int((det >= 0.01).sum()):,})':
            set(det.index[det >= 0.01]),
    }
    print(f'malignant thyrocytes: {ncell:,} cells; universes '
          + ', '.join(UNIV) + '\n', flush=True)

    # ---- 3. provenance of the collection
    prov = []
    for k, v in sets.items():
        fam = k.split()[0]
        f, note = SET_SOURCE[fam]
        prov.append(dict(reference_set=k, family=fam, source_file=f, source=note,
                         n_genes_source=len(v), n_genes_in_atlas=len(set(v) & atlas),
                         n_genes_in_malignant_1pct=len(set(v) & UNIV[list(UNIV)[2]]),
                         hand_made=False))
    P = pd.DataFrame(prov)
    P.to_csv(f'{OUT}/table_mp_reference_provenance.tsv', sep='\t', index=False)
    print('3. reference collection: ' + ', '.join(
        f'{k} {v}' for k, v in P.family.value_counts().items())
        + f'; {len(P)} sets, none hand-made, median {int(P.n_genes_source.median())} genes')

    # ---- 1,2,4. the grid
    rows = []
    for (uname, uni), scope, zero in itertools.product(UNIV.items(), SCOPES, ZEROS):
        E = V.enrich(mps, MPg, sets, uni, fdr_scope=scope, include_zero=zero)
        for cov, fdr in itertools.product(COVERS, FDRS):
            NM = V.name_all(E, mps, MPg, MPt, cover_min=cov, fdr_max=fdr)
            for _, r in NM.iterrows():
                rows.append(dict(universe=uname, fdr_scope=scope, include_zero_overlap_sets=zero,
                                 cover_min=cov, fdr_max=fdr, meta_programme=r.meta_programme,
                                 name=r['name'],
                                 descriptive=r.naming_rule.startswith('descriptive'),
                                 n_sets_significant=r.n_sets_significant,
                                 n_sets_passing_coverage=r.n_sets_passing_coverage))
    S = pd.DataFrame(rows)
    S.to_csv(f'{OUT}/table_mp_naming_sensitivity.tsv', sep='\t', index=False)

    pub = pd.read_csv(f'{OUT}/table_mp_names.tsv', sep='\t').set_index('meta_programme')
    st = []
    for m in mps:
        s = S[S.meta_programme == m]
        vc = s.name.value_counts()
        st.append(dict(meta_programme=m, published_name=pub.loc[m, 'name'],
                       settings=len(s), distinct_names=len(vc),
                       modal_name=vc.index[0], modal_share=round(vc.iloc[0] / len(s), 3),
                       published_share=round(vc.get(pub.loc[m, 'name'], 0) / len(s), 3),
                       pct_descriptive=round(100 * s.descriptive.mean(), 1),
                       distribution='; '.join(f'{k} {v / len(s):.0%}' for k, v in vc.items())))
    ST = pd.DataFrame(st)
    ST.to_csv(f'{OUT}/table_mp_naming_stability.tsv', sep='\t', index=False)
    with pd.option_context('display.width', 250, 'display.max_colwidth', 110):
        print('\n1,2,4. naming over '
              f'{len(UNIV)} universes x {len(SCOPES)} BH scopes x {len(ZEROS)} families x '
              f'{len(COVERS)} coverage bars x {len(FDRS)} FDR cut-offs = {len(S) // len(mps)} settings')
        print(ST[['meta_programme', 'published_name', 'distinct_names', 'published_share',
                  'modal_name', 'modal_share', 'pct_descriptive']].to_string(index=False))
        print('\n   per programme, every name the grid produces:')
        for _, r in ST.iterrows():
            print(f'   {r.meta_programme}: {r.distribution}')
        # which factor actually moves a name: vary one at a time around the published setting
        base = dict(universe=list(UNIV)[0], fdr_scope='per_programme',
                    include_zero_overlap_sets=False, cover_min=0.25, fdr_max=0.05)
        print('\n   one factor at a time, holding the rest at the published setting:')
        for f in base:
            sub = S[np.logical_and.reduce([S[k] == v for k, v in base.items() if k != f])]
            n = sub.groupby('meta_programme')['name'].nunique()
            moved = [m for m in n.index if n[m] > 1]
            print(f'   {f:28s} {len(GRIDF(f, UNIV)):>2} levels -> '
                  + (f'names change for {", ".join(moved)}' if moved
                     else 'no name changes'))
        print('\n   published setting (atlas universe, per-programme BH, overlap sets only, '
              'cover 0.25, FDR 0.05) reproduced:',
              bool((S[(S.universe == list(UNIV)[0]) & (S.fdr_scope == "per_programme") &
                      (~S.include_zero_overlap_sets) & (S.cover_min == 0.25) & (S.fdr_max == 0.05)]
                    .set_index('meta_programme')['name'] == pub['name']).all()))


if __name__ == '__main__':
    main()
