"""Single-cell evidence for the states the assignment audit left unresolved.

population_assignment_audit decides a state's population from two compartment-level summaries, the
279-gene panel and the pseudobulk profile, and moves nothing where they disagree. A summary over
tens of thousands of cells cannot separate a cell carrying two programmes from two populations that
each carry one, nor either from a doublet, so this goes back to the cells.

Covered: every state the audit did not confirm on marker evidence - at the frozen mapping Myeloid_10
and Myeloid_21 (UNRESOLVED) and the seven SUPPORTED BY PROFILE states - plus TNK_25, confirmed as
ILC only because CD3E and CD3D fall below the majority rule that bars the CD3-negative populations,
the one place in the audit where a detection fraction rather than a score decides an assignment.

Five lines of evidence, none of which reads a clinical variable or any TCGA result:

 1. recurrence      cells, patients, samples, datasets and tissues carrying the state, the largest
                    single-patient and single-dataset share, and in how many individual patients
                    each candidate population wins the marker test run inside that patient alone.
 2. co-expression   per cell, how many of each candidate population's positive markers are detected,
                    as a joint distribution, and the co-detection of each candidate pair against
                    independence. Two populations mixed in one cluster give a ratio near 1; one
                    population carrying two programmes gives a ratio above it.
 3. doublet         dbl_score (scDblFinder), decontX contamination, genes and UMI per cell against
                    the state's own compartment; if the cells carrying both programmes are
                    monocyte-macrophage doublets they must have more UMI, more genes and a higher
                    doublet score than the cells carrying one.
 4. external        CellTypist Immune_All_Low labels, an external model's opinion never used to
                    build the atlas; and whether the state replicates in the independent external
                    cohort (external_state_recovery), with how many sources.
 5. CD3 in TNK_25   whether the CD3E and CD3D transcript is ambient. Four tests, each of which can
                    come out either way: the level against non-T compartments of the same patients,
                    which is the ambient floor for those libraries; counts per positive cell;
                    co-detection of CD3E with CD3D, CD3G, CD2 and TRAC against independence, since
                    ambient transcripts arrive independently and a T cell's do not; and the relation
                    between a cell's decontX contamination estimate and its CD3 detection.

Output: results/v5_states/table_unresolved_recurrence.tsv
        results/v5_states/table_unresolved_patient_preference.tsv
        results/v5_states/table_unresolved_coexpression.tsv
        results/v5_states/table_unresolved_qc.tsv
        results/v5_states/table_unresolved_external.tsv
        results/v5_states/table_tnk25_cd3_evidence.tsv
"""
import os, sys, warnings
import numpy as np, pandas as pd, anndata as ad, scipy.sparse as sp
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from state_annotation.population_layer import POP
from state_annotation.population_assignment_audit import REF
warnings.filterwarnings('ignore')

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
OUT = f'{ROOT}/results/v5_states'
EV = f'{OUT}/table_population_assignment_evidence.tsv'
MIN_PAT_CELLS = 20        # a patient enters the per-patient marker test at >= 20 cells of the state,
                          # the same floor derive_cell_states uses for state recurrence
EXTRA = ['TNK_25']        # confirmed, but only because a hard exclusion did not fire: see the docstring

S2P = {s: p for c in POP.values() for p, ss in c.items() for s in ss}
P2C = {p: c for c, v in POP.items() for p in v}
C2P = {c: list(v) for c, v in POP.items()}


def candidates(row):
    """The populations in play for a state: assigned, marker argmax, profile argmax, and anything
    within one marker-score point of the argmax. Taken from the evidence table, not hand-listed."""
    cs = [row.assigned_population, row.marker_best_population]
    if isinstance(row.profile_best_population, str) and row.profile_best_population:
        cs.append(row.profile_best_population)
    sc = dict(kv.split('=') for kv in row.all_scores.split('; '))
    top = max(float(v) for v in sc.values())
    cs += [p for p, v in sc.items() if float(v) >= top - 1.0]
    out = []
    for p in cs:
        if p not in out and p in REF:
            out.append(p)
    return out


def main():
    E = pd.read_csv(EV, sep='\t').set_index('state')
    targets = [s for s in E.index if not str(E.loc[s, 'verdict']).startswith(('CONFIRMED', 'STATE-DEFINED'))]
    targets += [s for s in EXTRA if s not in targets]
    CAND = {s: candidates(E.loc[s]) for s in targets}
    print('states examined:', ', '.join(f'{s} [{E.loc[s, "verdict"]}]' for s in targets), flush=True)

    genes = sorted({g for s in targets for p in CAND[s] for g in REF[p][0]}
                   | {g for s in targets for p in CAND[s] for g in REF[p][1]}
                   | {'CD3E', 'CD3D', 'CD3G', 'CD2', 'TRAC', 'TRBC1', 'TRBC2', 'TRDC', 'TRGC1',
                      'PTPRC', 'EPCAM', 'KRT18', 'LUM', 'PECAM1', 'LYZ', 'CD68', 'MS4A1'})

    cells = pd.read_parquet(f'{ROOT}/results/v3_figures/data/cells.parquet',
                            columns=['patient', 'sample', 'dataset', 'tissue', 'state',
                                     'state_comp', 'compartment', 'n_genes', 'total_counts',
                                     'pct_mt', 'dbl_score', 'decontX_contamination'])
    A = ad.read_h5ad(f'{ROOT}/data/processed/v3/scrna_atlas_v2.h5ad', backed='r')
    obs = cells.reindex(A.obs_names)
    gi = pd.Index(A.var_names).get_indexer(genes)
    assert (gi >= 0).all(), f'gene missing from the atlas: {[g for g, i in zip(genes, gi) if i < 0]}'

    # cells needed: every cell of a compartment that contains a target state, plus - for the ambient
    # floor in test 5 - every cell of the patients carrying TNK_25, whatever its compartment
    comps = sorted({E.loc[s, 'compartment'] for s in targets})
    need = obs.state_comp.isin(comps).values
    if 'TNK_25' in targets:
        pats = set(obs.patient[obs.state == 'TNK_25'].dropna())
        need |= obs.patient.isin(pats).values
    rows = np.flatnonzero(need)
    print(f'reading {len(rows):,} cells x {len(genes)} genes', flush=True)
    CNT = np.zeros((len(rows), len(genes)), dtype=np.float32)
    pos = 0
    CH = 40000
    for st in range(0, A.n_obs, CH):
        en = min(st + CH, A.n_obs)
        m = need[st:en]
        if not m.any():
            continue
        X = A.layers['counts'][st:en]
        X = X[m] if sp.issparse(X) else sp.csr_matrix(X[m])
        CNT[pos:pos + m.sum()] = np.asarray(X[:, gi].todense())
        pos += m.sum()
    assert pos == len(rows)
    D = pd.DataFrame(CNT, columns=genes, index=obs.index[rows])
    O = obs.iloc[rows]
    ext_obs = A.obs[['celltypist_immune']].iloc[rows]

    rec, pref, coex, qc, extn = [], [], [], [], []
    for s in targets:
        m = (O.state == s).values
        rec.append(recurrence(s, O, m, E))
        pref += patient_preference(s, O, D, m, CAND[s], E)
        coex += coexpression(s, D, m, CAND[s], O)
        qc += qc_evidence(s, O, D, m, CAND[s], E)
        extn += external(s, ext_obs, m, E)

    _w(pd.DataFrame(rec), 'table_unresolved_recurrence.tsv')
    _w(pd.DataFrame(pref), 'table_unresolved_patient_preference.tsv')
    _w(pd.DataFrame(coex), 'table_unresolved_coexpression.tsv')
    _w(pd.DataFrame(qc), 'table_unresolved_qc.tsv')
    _w(pd.DataFrame(extn), 'table_unresolved_external.tsv')
    if 'TNK_25' in targets:
        _w(cd3_evidence(O, D), 'table_tnk25_cd3_evidence.tsv')


def _w(T, name):
    T.to_csv(f'{OUT}/{name}', sep='\t', index=False)
    print(f'\n=== {name} ({len(T)} rows)')
    with pd.option_context('display.width', 250, 'display.max_columns', 60):
        print(T.to_string(index=False))


# ------------------------------------------------------------------ 1. recurrence
def recurrence(s, O, m, E):
    o = O[m]
    n = len(o)
    pc = o.patient.value_counts()
    dc = o.dataset.value_counts()
    return dict(state=s, verdict=E.loc[s, 'verdict'], assigned=E.loc[s, 'assigned_population'],
                cells=n, patients=o.patient.nunique(), samples=o['sample'].nunique(),
                datasets=o.dataset.nunique(),
                patients_ge20=int((pc >= MIN_PAT_CELLS).sum()),
                max_patient_share=round(pc.iloc[0] / n, 3),
                max_dataset_share=round(dc.iloc[0] / n, 3),
                median_cells_per_patient=int(pc.median()),
                tissues='/'.join(f'{k}:{v}' for k, v in o.tissue.value_counts().items() if v))


# ------------------------------------------------------------------ 1b. per-patient preference
def patient_preference(s, O, D, m, cands, E):
    """The compartment marker test, run inside each patient separately.

    Within one patient, z-score each gene across that patient's states of the same compartment, then
    score every candidate population exactly as population_assignment_audit does (mean positive z minus mean contradictory
    z). The winner is that patient's own preference. This is the audit's statistic with the patient
    as the universe, so a disagreement between patients is visible instead of averaged away."""
    comp = E.loc[s, 'compartment']
    rows = []
    sel = (O.state_comp == comp).values
    Os, Ds = O[sel], D[sel]
    for pat, idx in Os.groupby('patient', observed=True).groups.items():
        sub = Os.loc[idx]
        if (sub.state == s).sum() < MIN_PAT_CELLS:
            continue
        g = Ds.loc[idx].groupby(sub.state.values, observed=True).mean()
        g = g[g.index.isin([q for q in S2P if P2C[S2P[q]] == comp])]
        if len(g) < 3 or s not in g.index:
            continue
        L = np.log1p(g)
        Z = (L - L.mean()) / L.std(ddof=0).replace(0, np.nan)
        sc = {}
        for p in cands:
            pz = float(Z.loc[s, REF[p][0]].mean())
            nz = float(Z.loc[s, REF[p][1]].mean()) if REF[p][1] else 0.0
            sc[p] = pz - nz
        if not np.isfinite(list(sc.values())).all():
            continue
        win = max(sc, key=sc.get)
        rows.append(dict(state=s, patient=str(pat), cells=int((sub.state == s).sum()),
                         states_in_patient=len(g), winner=win,
                         **{f'score_{p}': round(sc[p], 3) for p in cands}))
    T = pd.DataFrame(rows)
    if len(T):
        tally = T.winner.value_counts()
        rows.append(dict(state=s, patient=f'ALL ({len(T)} patients)', cells=int(T.cells.sum()),
                         states_in_patient=-1,
                         winner='; '.join(f'{k} {v}/{len(T)}' for k, v in tally.items()),
                         **{f'score_{p}': round(T[f'score_{p}'].median(), 3) for p in cands}))
    return rows


# ------------------------------------------------------------------ 2. co-expression
def coexpression(s, D, m, cands, O=None):
    """Per cell, the number of each candidate's positive markers detected, and pairwise co-detection
    against independence. r = P(A and B) / (P(A) P(B)); r ~ 1 means the two programmes occur in
    unrelated cells, r > 1 means the same cells carry both.

    Detection of at least one marker saturates in deeply sequenced states, so three further
    measures are reported, none of which needs a positivity cut: detection of at least a majority
    of each programme's markers, and the Spearman correlation across the state's cells between the
    two programmes' per-cell scores (mean log CP10K over the markers). A cluster that is two
    populations mixed together gives a negative within-state correlation, because a cell is one or
    the other; a single population carrying two programmes gives zero or positive."""
    d = D[m] > 0
    k = {p: d[REF[p][0]].sum(1) for p in cands}
    pos = {p: (k[p] >= 1) for p in cands}
    sco = {}
    if O is not None:
        cp = np.log1p(D[m].values / np.maximum(O.total_counts.values[m][:, None], 1) * 1e4)
        cp = pd.DataFrame(cp, columns=D.columns)
        sco = {p: cp[REF[p][0]].mean(1).values for p in cands}
    rows = []
    for i, a in enumerate(cands):
        for b in cands[i + 1:]:
            pa, pb = pos[a].mean(), pos[b].mean()
            both = (pos[a] & pos[b]).mean()
            ja = int(np.ceil(len(REF[a][0]) / 2)); jb = int(np.ceil(len(REF[b][0]) / 2))
            pa2 = (k[a] >= ja).mean(); pb2 = (k[b] >= jb).mean()
            both2 = ((k[a] >= ja) & (k[b] >= jb)).mean()
            rho = (stats.spearmanr(sco[a], sco[b])[0] if sco else np.nan)
            rows.append(dict(
                state=s, programme_A=a, programme_B=b, cells=int(m.sum()),
                n_markers_A=len(REF[a][0]), n_markers_B=len(REF[b][0]),
                pct_A_ge1=round(100 * pa, 1), pct_B_ge1=round(100 * pb, 1),
                pct_both_ge1=round(100 * both, 1),
                expected_both_ge1=round(100 * pa * pb, 1),
                ratio_ge1=round(both / (pa * pb), 3) if pa * pb else np.nan,
                majority_A=ja, majority_B=jb,
                pct_A_majority=round(100 * pa2, 1), pct_B_majority=round(100 * pb2, 1),
                pct_both_majority=round(100 * both2, 1),
                ratio_majority=round(both2 / (pa2 * pb2), 3) if pa2 * pb2 else np.nan,
                spearman_score_A_vs_B=round(rho, 3) if rho == rho else np.nan,
                median_markers_A=float(np.median(k[a])), median_markers_B=float(np.median(k[b])),
                markers_A='/'.join(REF[a][0]), markers_B='/'.join(REF[b][0])))
    return rows


# ------------------------------------------------------------------ 3. doublet evidence
def qc_evidence(s, O, D, m, cands, E):
    comp = E.loc[s, 'compartment']
    ref = O[(O.state_comp == comp).values]
    o = O[m]
    d = D[m] > 0
    k = {p: d[REF[p][0]].sum(1).values for p in cands}
    a, b = cands[0], cands[1]
    dp = (k[a] >= 1) & (k[b] >= 1)
    sp_ = ((k[a] >= 1) ^ (k[b] >= 1))
    out = [dict(state=s, group='state', cells=int(m.sum()),
                median_dbl_score=round(o.dbl_score.median(), 3),
                pct_dbl_above_comp_p95=round(100 * (o.dbl_score > ref.dbl_score.quantile(.95)).mean(), 1),
                median_decontX=round(o.decontX_contamination.median(), 3),
                median_genes=int(o.n_genes.median()), median_umi=int(o.total_counts.median()),
                median_pct_mt=round(o.pct_mt.median(), 2), note=''),
           dict(state=s, group=f'{comp} compartment', cells=len(ref),
                median_dbl_score=round(ref.dbl_score.median(), 3),
                pct_dbl_above_comp_p95=5.0,
                median_decontX=round(ref.decontX_contamination.median(), 3),
                median_genes=int(ref.n_genes.median()), median_umi=int(ref.total_counts.median()),
                median_pct_mt=round(ref.pct_mt.median(), 2), note='reference')]
    if dp.sum() >= 20 and sp_.sum() >= 20:
        for lab, sel in (('carries both programmes', dp), ('carries one programme', sp_)):
            oo = o[sel]
            out.append(dict(state=s, group=f'{lab} ({a} / {b})', cells=int(sel.sum()),
                            median_dbl_score=round(oo.dbl_score.median(), 3),
                            pct_dbl_above_comp_p95=round(100 * (oo.dbl_score > ref.dbl_score.quantile(.95)).mean(), 1),
                            median_decontX=round(oo.decontX_contamination.median(), 3),
                            median_genes=int(oo.n_genes.median()), median_umi=int(oo.total_counts.median()),
                            median_pct_mt=round(oo.pct_mt.median(), 2), note=''))
        tests = []
        for col in ('total_counts', 'n_genes', 'dbl_score'):
            u = stats.mannwhitneyu(o[col].values[dp], o[col].values[sp_], alternative='greater')
            tests.append(f'{col} P={u.pvalue:.2g}')
        out.append(dict(state=s, group='doublet test (both > one, one-sided Mann-Whitney)',
                        cells=int(dp.sum()), median_dbl_score=np.nan, pct_dbl_above_comp_p95=np.nan,
                        median_decontX=np.nan, median_genes=np.nan, median_umi=np.nan,
                        median_pct_mt=np.nan, note='; '.join(tests)))
    return out


# ------------------------------------------------------------------ 4. external concordance
def external(s, ext_obs, m, E):
    ct = ext_obs.celltypist_immune[m].astype(str).value_counts()
    rep = f'{ROOT}/results/v3_external/table_external_state_replication.tsv'
    r = {}
    if os.path.exists(rep):
        R = pd.read_csv(rep, sep='\t').set_index('state')
        if s in R.index:
            r = dict(external_pooled_AUROC=R.loc[s, 'pooled_best_AUROC'],
                     external_pooled_replicated=R.loc[s, 'pooled_replicated'],
                     external_sources_replicated=f"{R.loc[s, 'sources_replicated']}/{R.loc[s, 'sources_tested']}")
    return [dict(state=s, assigned=E.loc[s, 'assigned_population'], cells=int(m.sum()),
                 celltypist_top=' | '.join(f'{k} {100 * v / m.sum():.1f}%' for k, v in ct.head(5).items()),
                 celltypist_n_labels=int((ct > 0).sum()), **r)]


# ------------------------------------------------------------------ 5. CD3 in TNK_25
def cd3_evidence(O, D):
    """Is the CD3E/CD3D transcript in TNK_25 ambient? Four tests that can each come out either way."""
    CD3 = ['CD3E', 'CD3D', 'CD3G', 'CD2', 'TRAC']
    s = 'TNK_25'
    pats = set(O.patient[O.state == s].dropna())
    inpat = O.patient.isin(pats).values
    tnk = (O.state_comp == 'TNK').values
    tstates = [q for q in S2P if P2C[S2P[q]] == 'TNK' and S2P[q] not in ('NK cell', 'ILC')]
    groups = {
        f'{s} (ILC)': (O.state == s).values,
        'T/NK states assigned to a T population': O.state.isin(tstates).values & tnk,
        'NK cell population': O.state.isin([q for q in S2P if S2P[q] == 'NK cell']).values,
        'non-T/NK cells, same patients (ambient floor)': inpat & ~tnk & O.compartment.notna().values,
    }
    rows = []
    for lab, g in groups.items():
        d = D[g]
        n = int(g.sum())
        r = dict(group=lab, cells=n, median_decontX=round(O.decontX_contamination[g].median(), 3))
        for x in CD3:
            r[f'{x}_pct'] = round(100 * (d[x] > 0).mean(), 2)
            r[f'{x}_counts_per_positive_cell'] = round(d[x][d[x] > 0].mean(), 2) if (d[x] > 0).any() else 0.0
        rows.append(r)
    # restrict the ambient floor to the same patients AND the same samples as TNK_25
    T = pd.DataFrame(rows)

    # co-detection against independence, within TNK_25 and within bona fide T cells
    g = (O.state == s).values
    extra = []
    for lab, sel in (('TNK_25', g), ('T populations', O.state.isin(tstates).values & tnk)):
        d = D[sel] > 0
        pe = d.CD3E.mean()
        for x in ['CD3D', 'CD3G', 'CD2', 'TRAC']:
            px = d[x].mean()
            both = (d.CD3E & d[x]).mean()
            extra.append(dict(group=f'{lab}: CD3E with {x}', cells=int(sel.sum()),
                              pct_CD3E=round(100 * pe, 2), pct_other=round(100 * px, 2),
                              pct_both=round(100 * both, 2),
                              expected_if_independent=round(100 * pe * px, 2),
                              ratio=round(both / (pe * px), 3) if pe * px else np.nan))
    X = pd.DataFrame(extra)

    # does a cell's CD3 detection track its own ambient estimate?
    o = O[g]
    d = D[g]
    q = pd.qcut(o.decontX_contamination, 4, labels=['Q1 lowest', 'Q2', 'Q3', 'Q4 highest'],
                duplicates='drop')
    byq = pd.DataFrame({'group': [f'TNK_25 decontX quartile {k}' for k in q.cat.categories],
                        'cells': q.value_counts().reindex(q.cat.categories).values})
    for x in ['CD3E', 'CD3D', 'KIT', 'IL7P' if 'IL7P' in d else 'IL7R']:
        byq[f'{x}_pct'] = [round(100 * (d[x][(q == k).values] > 0).mean(), 2) for k in q.cat.categories]
    rho, pv = stats.spearmanr(o.decontX_contamination, d.CD3E)
    byq.loc[len(byq)] = ['Spearman decontX vs CD3E counts', len(o)] + \
                        [round(rho, 3), round(pv, 4)] + [np.nan] * (byq.shape[1] - 4)

    # are the CD3-positive cells of TNK_25 the same cells as the ILC-marker-positive ones, or a
    # separate subset sitting inside the cluster? A negative correlation says separate subset.
    cp = np.log1p(D[g].values / np.maximum(o.total_counts.values[:, None], 1) * 1e4)
    cp = pd.DataFrame(cp, columns=D.columns)
    tsc = cp[['CD3E', 'CD3D', 'CD3G', 'TRAC']].mean(1).values
    isc = cp[REF['ILC'][0]].mean(1).values
    nk = cp[[x for x in REF['NK cell'][0] if x in cp]].mean(1).values
    cd3p = (d[['CD3E', 'CD3D', 'CD3G', 'TRAC']] > 0).sum(1).values >= 2
    ilcp = (d[REF['ILC'][0]] > 0).sum(1).values >= 2
    sub = pd.DataFrame([
        dict(group='TNK_25: Spearman T-cell score vs ILC score across cells', cells=len(o),
             ratio=round(stats.spearmanr(tsc, isc)[0], 3)),
        dict(group='TNK_25: Spearman T-cell score vs NK score across cells', cells=len(o),
             ratio=round(stats.spearmanr(tsc, nk)[0], 3)),
        dict(group='TNK_25: >=2 CD3/TRAC genes and >=2 ILC markers', cells=int((cd3p & ilcp).sum()),
             pct_both=round(100 * (cd3p & ilcp).mean(), 2),
             pct_CD3E=round(100 * cd3p.mean(), 2), pct_other=round(100 * ilcp.mean(), 2),
             expected_if_independent=round(100 * cd3p.mean() * ilcp.mean(), 2),
             ratio=round((cd3p & ilcp).mean() / (cd3p.mean() * ilcp.mean()), 3)),
        dict(group='TNK_25: >=2 CD3/TRAC genes and NO ILC marker', cells=int((cd3p & ~ilcp).sum()),
             pct_both=round(100 * (cd3p & ~ilcp).mean(), 2)),
    ])
    return pd.concat([T, X, byq, sub], ignore_index=True)


if __name__ == '__main__':
    main()
