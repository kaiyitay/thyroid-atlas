"""Re-audit every state-to-population assignment against marker evidence.

All 87 microenvironmental states are tested, not only the three the pre-submission audit found
sitting in a population whose canonical markers they do not express. This is the assignment layer's
equivalent of state_nomenclature_evidence.

Inputs, and only these:
  - the 279-gene canonical annotation panel (results/v5_states/panel_{mean,frac}_v3c.tsv);
  - positive and contradictory markers per population, from the same published taxonomies the
    population names come from (REF below, one source per entry);
  - the full pseudobulk transcriptome, for a profile check independent of the panel.
No downstream clinical association, TCGA result, abundance test or significance is read here, and
none may be.

Per state and per candidate population of the same compartment:
  pos_z   mean of the state's z-scored log mean expression over that population's positive markers;
          z is taken across the states of the compartment.
  neg_z   the same over the contradictory markers - genes a cell of that population should not
          carry.
  score   pos_z - neg_z.
  detect  the highest detection fraction the state reaches on any positive marker, so a state can
          be flagged for expressing none of them whatever the z-scores do.
  prof_r  Pearson correlation of the state's log mean pseudobulk profile with the population
          centroid over the compartment's N_HVG most variable genes, the state always left out of
          the centroid. Undefined for a population of one state. The leave-one-out construction is
          asserted in profile_corr and verified again by population_assignment_sensitivity.
  prof_support
          fraction of N_BOOT gene bootstraps in which the leading population still beats the
          assigned one. A profile preference of 0.9743 over 0.9737 is not a preference.
  prof_support_patient
          the same ordering under a leave-one-patient-out jackknife, over the patients contributing
          to the compartment. Gene resampling asks whether the preference rests on a few genes;
          this asks whether it rests on a few patients.

Verdict per state, from the two tests and nothing else:
  CONFIRMED             the assigned population is the marker argmax (and detect >= DETECT_MIN).
  SUPPORTED BY PROFILE  another population is the marker argmax but the profile names the assigned
                        one; the two tests disagree, so the assignment stands.
  REASSIGN              both tests name the SAME alternative and the profile preference clears the
                        support requirement. The only case that moves.
  UNRESOLVED            the assigned population is the argmax of neither test and the two tests name
                        different alternatives. Left for a human; nothing is moved.
  STATE-DEFINED         the population names a programme, not a lineage, so the lineage test does
                        not apply; the state qualifies if it carries the programme.
No state is reassigned here: freeze_population_mapping applies this evidence.

The thresholds are arguments of audit(), not constants of the analysis;
population_assignment_sensitivity runs this function over a grid of all of them. The module-level
values are the reported setting and the defaults.

Output: results/v5_states/table_population_assignment_evidence.tsv
        results/v5_states/table_population_marker_reference.tsv
"""
import os, sys, zlib, warnings
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from state_annotation.population_layer import POP
warnings.filterwarnings('ignore')

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
OUT = f'{ROOT}/results/v5_states'
DETECT_MIN = 0.25          # the threshold state_nomenclature_evidence already uses for "this state expresses this marker"
HARD_MIN = 0.50            # a categorical exclusion needs the gene in the MAJORITY of the state's
                           # cells: "this state is of that lineage", not "some of its cells are"
N_HVG = 2000
N_BOOT = 1000              # gene bootstraps for the profile ordering
SUPPORT_MIN = 0.95         # a profile preference counts only if it survives 95% of them
MARKER_MARGIN_MIN = 0.0    # marker-score margin a challenger must clear to move a state
PROFILE_MARGIN_MIN = 0.0   # profile-r margin a challenger must clear to move a state
SUPPORT_KIND = 'gene'      # which resampling must clear SUPPORT_MIN: gene | patient | both

# ---------------------------------------------------------------- the marker reference
# pos: genes a cell of this population carries. neg: genes it should not, because they belong
# to a sibling lineage. Both are restricted to the 279-gene panel, which was fixed before this
# audit and is not changed by it.
#
# Provenance of the lists, re-verified against the cited papers on 28 Dec 2026. A paper is
# named only for the populations it
# actually defines. The earlier version of this table credited one source per compartment, which
# attributed 10 of the 32 populations to a paper that does not describe them - most conspicuously
# the four B and plasma populations, credited to a pan-cancer T-cell atlas. The rest rest on
# canonical lineage markers in general use that no single published taxonomy owns; they are
# labelled as such rather than given a citation after the fact, because the markers were not in
# fact taken from any one paper and a citation added now would be false provenance.
#
# The reference field is documentation. It is reported in Supplementary Table S8b and is not read
# by the scoring, so nothing in the assignment changes when it changes.
Z21 = 'Zheng et al., Science 374:abe6474 (2021)'          # 41 CD4/CD8 T-cell meta-clusters
C21 = 'Cheng et al., Cell 184:792-809 (2021)'             # pan-cancer myeloid, incl. DC and mast
E19 = 'Elyada et al., Cancer Discov 9:1102-1123 (2019)'   # iCAF / myCAF / apCAF
K23 = 'Cords et al., Nat Commun 14:4294 (2023)'           # nine CAF phenotypes and one pericyte
G20 = 'Goveia et al., Cancer Cell 37:21-36 (2020)'        # lung tumour endothelial taxonomy
CAN = 'canonical lineage markers; no single source taxonomy'

REF = {
 # ---- T/NK: the five CD4/CD8 types follow Zheng et al.; NK, gd T, ILC and the
 # cycling/ISG state are canonical lineage markers
 'CD4 naive/memory':    (['CCR7', 'SELL', 'TCF7', 'LEF1', 'IL7R'],
                         ['CD8A', 'CD8B', 'FOXP3', 'GZMB', 'PRF1', 'TRDC', 'KLRF1'], Z21),
 'CD4 helper':          (['CXCL13', 'CD40LG', 'PDCD1'],
                         ['CD8A', 'CD8B', 'FOXP3', 'KLRF1', 'TRDC', 'CCR7', 'SELL'], Z21),
 'CD4 Treg':            (['FOXP3', 'IL2RA', 'CTLA4', 'TNFRSF18', 'TNFRSF4'],
                         ['CD8A', 'CD8B', 'KLRF1', 'GNLY', 'TRDC'], Z21),
 'CD8 effector/memory': (['CD8A', 'CD8B', 'GZMK', 'GZMA', 'CCL5'],
                         ['CD4', 'FOXP3', 'CD40LG', 'KLRF1', 'TRDC'], Z21),
 'CD8 exhausted':       (['PDCD1', 'LAG3', 'HAVCR2', 'TOX', 'ENTPD1', 'CTLA4', 'CD8A'],
                         ['FOXP3', 'KLRF1', 'CD40LG', 'CCR7', 'SELL'], Z21),
 'NK cell':             (['KLRF1', 'NCAM1', 'FGFBP2', 'GNLY', 'TYROBP'],
                         ['CD3E', 'CD3D', 'CD8B', 'TRDC', 'CD40LG', 'FOXP3'], CAN),
 'γδ T cell':           (['TRDC', 'TRGC1'],
                         ['CD4', 'FOXP3', 'CD40LG', 'KLRF1', 'NCAM1'], CAN),
 'ILC':                 (['KIT', 'AREG', 'RORC', 'IL7R'],
                         ['CD3E', 'CD3D', 'CD8A', 'CD8B', 'GZMB', 'TRDC', 'FOXP3'], CAN),
 'ISG+ / cycling T':    (['ISG15', 'IFI6', 'MX1', 'MKI67', 'STMN1', 'TOP2A'],
                         [], CAN),
 # ---- myeloid: Cheng et al. where that atlas defines the type; GPNMB+ TAM,
 # inflammatory macrophage and the cycling state are canonical markers
 'Monocyte':                (['FCN1', 'S100A8', 'S100A9', 'VCAN', 'CD14', 'CSF3R'],
                             ['C1QA', 'C1QB', 'C1QC', 'APOE', 'MRC1', 'CD163', 'MARCO',
                              'CD1C', 'LAMP3', 'LILRA4', 'TPSAB1'], C21),
 'Resident macrophage':     (['FOLR2', 'LYVE1', 'MRC1', 'CD163', 'MARCO'],
                             ['FCN1', 'VCAN', 'S100A8', 'CD1C', 'LILRA4', 'SPP1', 'GPNMB',
                              'TPSAB1'], C21),
 'C1Q+ macrophage':         (['C1QA', 'C1QB', 'C1QC', 'APOE', 'APOC1'],
                             ['FCN1', 'VCAN', 'S100A8', 'CD1C', 'LILRA4', 'TPSAB1',
                              'FOLR2', 'LYVE1', 'MARCO', 'GPNMB', 'SPP1'], C21),
 'SPP1+ TAM':               (['SPP1', 'TREM2'],
                             ['FCN1', 'VCAN', 'S100A8', 'CD1C', 'LILRA4', 'TPSAB1'], C21),
 'GPNMB+ TAM':              (['GPNMB', 'APOC1', 'TREM2'],
                             ['FCN1', 'VCAN', 'S100A8', 'CD1C', 'LILRA4', 'TPSAB1'], CAN),
 'Inflammatory macrophage': (['IL1B', 'CXCL8', 'CCL3', 'CCL4', 'PLAUR', 'EREG', 'CXCL9',
                              'CXCL10', 'GBP1'],
                             ['CD1C', 'LILRA4', 'TPSAB1', 'FOLR2', 'MARCO'], CAN),
 'Dendritic cell':          (['CD1C', 'FCER1A', 'CLEC10A', 'CLEC9A', 'XCR1', 'IRF8', 'LAMP3',
                              'LILRA4', 'IL3RA', 'TCF4', 'CD1A', 'CD207'],
                             ['C1QA', 'C1QB', 'FCN1', 'VCAN', 'TPSAB1', 'MARCO'], C21),
 'Cycling myeloid':         (['MKI67', 'STMN1', 'TOP2A', 'HMGB2'], [], CAN),
 'Mast cell':               (['CPA3', 'TPSAB1', 'MS4A2', 'KIT'],
                             ['C1QA', 'FCN1', 'CD1C', 'LILRA4'], C21),
 # ---- B and plasma: canonical B-lineage markers, no source taxonomy
 'Naive/activated B': (['MS4A1', 'CD79A', 'IGHD', 'IGHM', 'FCER2', 'CD83', 'CD69'],
                       ['MZB1', 'JCHAIN', 'SDC1', 'XBP1', 'RGS13', 'AICDA', 'MKI67'], CAN),
 'Memory B':          (['MS4A1', 'CD27', 'BANK1', 'FCRL4', 'FCRL5', 'ITGAX', 'TBX21'],
                       ['IGHD', 'FCER2', 'MZB1', 'JCHAIN', 'RGS13', 'AICDA'], CAN),
 'Germinal-centre B': (['RGS13', 'AICDA', 'BCL6', 'LMO2', 'MEF2B', 'MKI67', 'HMGB2'],
                       ['IGHD', 'FCER2', 'MZB1', 'JCHAIN', 'SDC1'], CAN),
 'Plasma cell':       (['MZB1', 'JCHAIN', 'SDC1', 'XBP1', 'PRDM1', 'IGHA1', 'IGHG1', 'IGKC'],
                       ['MS4A1', 'IGHD', 'FCER2', 'CR2', 'CD83'], CAN),
 # ---- stroma: iCAF/myCAF from Elyada et al., pericytes from Cords et al.;
 # the generic fibroblast and smooth-muscle lists are canonical
 'Inflammatory CAF':    (['CFD', 'CXCL12', 'C7', 'PI16', 'DPT', 'IL6', 'CCL2', 'APOD'],
                         ['ACTA2', 'TAGLN', 'MYH11', 'RGS5', 'NOTCH3', 'CTHRC1', 'POSTN',
                          'COL11A1', 'MMP11'], E19),
 'Myofibroblastic CAF': (['CTHRC1', 'POSTN', 'COL11A1', 'MMP11', 'FAP', 'ACTA2', 'TAGLN'],
                         ['RGS5', 'NOTCH3', 'MYH11', 'DES', 'CFD', 'PI16', 'C7'], E19),
 'Fibroblast':          (['LUM', 'DCN', 'COL1A1', 'COL1A2', 'COL3A1', 'PDGFRA', 'MGP', 'FBLN1'],
                         ['RGS5', 'NOTCH3', 'MCAM', 'MYH11', 'DES', 'KCNJ8', 'HIGD1B',
                          'CTHRC1', 'POSTN', 'COL11A1', 'MMP11', 'FAP', 'CFD', 'PI16', 'C7'], CAN),
 'Pericyte':            (['RGS5', 'NOTCH3', 'HIGD1B', 'KCNJ8', 'PDGFRB', 'MCAM'],
                         ['LUM', 'DCN', 'PDGFRA', 'MYH11', 'CNN1', 'DES', 'PECAM1'], K23),
 'Smooth muscle':       (['MYH11', 'CNN1', 'DES', 'PLN', 'ACTA2', 'TAGLN'],
                         ['LUM', 'DCN', 'PDGFRA', 'RGS5', 'HIGD1B', 'KCNJ8'], CAN),
 # ---- endothelium, Goveia et al. taxonomy
 'Arterial EC':       (['GJA4', 'GJA5', 'HEY1', 'SEMA3G', 'EFNB2', 'FBLN5'],
                       ['ACKR1', 'SELP', 'SELE', 'CA4', 'PROX1', 'CCL21', 'PDPN', 'ESM1'], G20),
 'Capillary EC':      (['CA4', 'RGCC', 'PLVAP', 'FLT1'],
                       ['GJA5', 'HEY1', 'SEMA3G', 'ACKR1', 'SELP', 'PROX1', 'CCL21',
                        'ESM1', 'MYH11'], G20),
 'Venous EC':         (['ACKR1', 'SELP', 'SELE', 'VCAM1', 'CCL14', 'VWF'],
                       ['GJA5', 'HEY1', 'SEMA3G', 'PROX1', 'CCL21', 'ESM1', 'CA4'], G20),
 'Angiogenic/tip EC': (['ESM1', 'APLN', 'ANGPT2', 'PGF', 'COL4A1', 'COL4A2', 'KDR', 'INSR'],
                       ['ACKR1', 'SELP', 'GJA5', 'PROX1', 'CCL21', 'CA4', 'SELE'], G20),
 'Lymphatic EC':      (['PROX1', 'PDPN', 'CCL21', 'MMRN1', 'TFF3', 'LYVE1'],
                       ['ACKR1', 'SELP', 'SELE', 'GJA5', 'CA4', 'ESM1', 'VWF'], G20),
}
# populations defined by a cell state rather than a lineage: the marker test still runs, but a
# REVIEW on one of these is a statement about programme intensity, not about identity.
STATE_LIKE = {'ISG+ / cycling T', 'Cycling myeloid'}

# residual populations: "of this lineage, but not one of the specific types beside it". Their
# contradictory list carries the siblings' defining genes, so a state that qualifies as a
# specific type cannot win the residual category by expressing the lineage's generic genes.
RESIDUAL = {'C1Q+ macrophage', 'Fibroblast'}

# categorical lineage exclusions: a state carrying one of these in the majority of its cells
# (HARD_MIN) cannot be of that population whatever its scores, because the gene marks a different
# lineage outright. The majority rule keeps a transcript detected in a minority of cells from
# barring a population; whether such a transcript is ambient is a separate question, answered for
# the one state where it decides anything (TNK_25) by unresolved_state_evidence, not assumed here.
HARD = {
 'NK cell':     ['CD3E', 'CD3D'],     # NK cells do not rearrange or express CD3
 'ILC':         ['CD3E', 'CD3D'],     # helper ILCs are CD3-negative by definition
 'γδ T cell':   ['CD4', 'CD8B', 'FOXP3'],
 'Plasma cell': ['MS4A1'],            # MS4A1 is lost on plasma-cell differentiation
}


def load_panel():
    MEAN = pd.read_csv(f'{OUT}/panel_mean_v3c.tsv', sep='\t', index_col=0)
    FRAC = pd.read_csv(f'{OUT}/panel_frac_v3c.tsv', sep='\t', index_col=0)
    missing = {g for p in REF for g in REF[p][0] + REF[p][1]} - set(MEAN.columns)
    assert not missing, f'marker not in the 279-gene panel: {sorted(missing)}'
    return MEAN, FRAC


def audit(mapping=None, panel=None, detect_min=DETECT_MIN, hard_min=HARD_MIN,
          n_hvg=N_HVG, n_boot=N_BOOT, support_min=SUPPORT_MIN,
          marker_margin_min=MARKER_MARGIN_MIN, profile_margin_min=PROFILE_MARGIN_MIN,
          support_kind=SUPPORT_KIND, prof=None):
    """Audit one mapping under one parameter setting and return the evidence table.

    mapping: {state: population}; None uses the mapping population_layer serves (frozen if present).
    prof: an optional (prof_r, gene_support, patient_support) triple from profile_corr, to be
          reused across parameter settings that do not change the profiles.
    """
    MEAN, FRAC = panel if panel is not None else load_panel()
    if mapping is None:
        mapping = {s: p for c in POP.values() for p, ss in c.items() for s in ss}
    S2P = dict(mapping)
    P2C = {p: c for c, v in POP.items() for p in v}
    comps = sorted({P2C[p] for p in S2P.values()})
    C2P = {c: [p for p in POP[c]] for c in comps}
    states = list(S2P)

    # z of log mean expression, taken within each compartment across its own states
    Z = pd.DataFrame(index=states, columns=MEAN.columns, dtype=float)
    for c in comps:
        ss = [s for s in states if P2C[S2P[s]] == c]
        L = np.log1p(MEAN.loc[ss])
        Z.loc[ss] = ((L - L.mean()) / L.std(ddof=0).replace(0, np.nan)).values

    if prof is None:
        prof = profile_corr(S2P, P2C, C2P, n_hvg=n_hvg, n_boot=n_boot)
    PR, BOOT, PAT = prof

    rows = []
    for s in states:
        assigned = S2P[s]
        comp = P2C[assigned]
        sc, barred = {}, {}
        for p in C2P[comp]:
            pos, neg, _src = REF[p]
            hit = [g for g in HARD.get(p, []) if float(FRAC.loc[s, g]) >= hard_min]
            pz = float(Z.loc[s, pos].mean())
            nz = float(Z.loc[s, neg].mean()) if neg else 0.0
            sc[p] = (pz - nz, pz, nz, float(FRAC.loc[s, pos].max()))
            if hit:
                barred[p] = ','.join(f'{g}={FRAC.loc[s, g]:.2f}' for g in hit)
        allowed = [p for p in sc if p not in barred] or list(sc)
        best = max(allowed, key=lambda p: sc[p][0])
        score, pz, nz, det = sc[assigned]
        bs = sc[best][0]
        pr = {k: v for k, v in PR.get(s, {}).items() if k not in barred}
        prof_best = max(pr, key=pr.get) if pr else ''
        off = prof_best and prof_best != assigned
        gsup = BOOT.get(s, {}).get(prof_best, np.nan) if off else np.nan
        psup = PAT.get(s, {}).get(prof_best, np.nan) if off else np.nan
        sup = {'gene': gsup, 'patient': psup, 'both': min(gsup, psup)}[support_kind]
        singleton = assigned not in pr
        mk_margin = bs - score
        pf_margin = (pr[prof_best] - pr[assigned]) if (off and not singleton) else np.nan

        if assigned in STATE_LIKE:
            # a state-defined population is not a lineage, so it is not tested against the
            # lineage populations: the question is only whether the state carries the programme
            verdict = 'STATE-DEFINED' if det >= detect_min else 'STATE-DEFINED (weak)'
        elif best == assigned:
            verdict = 'CONFIRMED' if det >= detect_min else 'CONFIRMED (weak detection)'
        elif prof_best == assigned:
            verdict = 'SUPPORTED BY PROFILE'
        elif singleton:
            verdict = 'UNRESOLVED (profile undefined: assigned population has one state)'
        elif prof_best and best == prof_best:
            if (sup >= support_min and mk_margin > marker_margin_min
                    and pf_margin > profile_margin_min):
                verdict = 'REASSIGN'
            elif sup >= support_min:
                verdict = 'UNRESOLVED (margin below requirement)'
            else:
                verdict = 'UNRESOLVED (profile preference within noise)'
        else:
            verdict = 'UNRESOLVED'
        rows.append(dict(
            state=s, compartment=comp, assigned_population=assigned,
            verdict=verdict,
            marker_best_population=best, marker_score_assigned=round(score, 3),
            marker_score_best=round(bs, 3), margin=round(mk_margin, 3),
            pos_z_assigned=round(pz, 3), neg_z_assigned=round(nz, 3),
            max_detect_assigned=round(det, 3),
            profile_best_population=prof_best,
            profile_r_assigned=round(pr.get(assigned, np.nan), 4) if pr else np.nan,
            profile_r_best=round(pr[prof_best], 4) if pr else np.nan,
            profile_margin=round(pf_margin, 4) if pf_margin == pf_margin else np.nan,
            profile_support=round(gsup, 3) if gsup == gsup else np.nan,
            profile_support_patient=round(psup, 3) if psup == psup else np.nan,
            population_kind=('state-defined' if assigned in STATE_LIKE else
                             'residual' if assigned in RESIDUAL else 'lineage-defined'),
            barred_by_hard_exclusion='; '.join(f'{p} ({v})' for p, v in barred.items()),
            positive_markers='/'.join(REF[assigned][0]),
            reference=REF[assigned][2],
            all_scores='; '.join(f'{p}={sc[p][0]:.2f}' for p in sorted(sc, key=lambda q: -sc[q][0])),
        ))
    return pd.DataFrame(rows).sort_values(['compartment', 'assigned_population', 'state'])


def main():
    panel = load_panel()
    T = audit(panel=panel)
    T.to_csv(f'{OUT}/table_population_assignment_evidence.tsv', sep='\t', index=False)

    P2C = {p: c for c, v in POP.items() for p in v}
    R = pd.DataFrame([dict(population=p, compartment=P2C[p],
                           positive_markers='/'.join(REF[p][0]),
                           contradictory_markers='/'.join(REF[p][1]),
                           reference=REF[p][2],
                           hard_exclusions='/'.join(HARD.get(p, [])),
                           population_kind=('state-defined' if p in STATE_LIKE else
                                            'residual' if p in RESIDUAL else 'lineage-defined'))
                      for p in REF])
    R.to_csv(f'{OUT}/table_population_marker_reference.tsv', sep='\t', index=False)

    print(T.verdict.value_counts().to_string())
    print()
    print(T[T.verdict != 'CONFIRMED'][['state', 'assigned_population', 'verdict',
                                       'marker_best_population', 'margin', 'max_detect_assigned',
                                       'profile_best_population', 'profile_support',
                                       'profile_support_patient']].to_string(index=False))


def _boot_corr(x, y, idx):
    """Pearson r of x against y over each bootstrap row of gene indices, vectorised."""
    X, Y = x[idx], y[idx]
    X = X - X.mean(1, keepdims=True); Y = Y - Y.mean(1, keepdims=True)
    return (X * Y).sum(1) / np.sqrt((X ** 2).sum(1) * (Y ** 2).sum(1))


def _centroids(sub, ss, S2P, pops):
    """Leave-one-out centroids: cent[p][q] never contains q, for every q and every p."""
    cent = {}
    for p in pops:
        members = [q for q in ss if S2P[q] == p]
        if not members:
            cent[p] = {}
            continue
        cent[p] = {}
        for q in ss:
            use = [o for o in members if o != q]
            cent[p][q] = sub.loc[use].mean().values if use else np.full(sub.shape[1], np.nan)
            assert q not in use, 'leave-one-out violated'
    return cent


def profile_corr(S2P, P2C, C2P, n_hvg=N_HVG, n_boot=N_BOOT, seed=0):
    """Pearson r of each state's log mean pseudobulk profile with each leave-one-out centroid,
    with a gene bootstrap and a leave-one-patient-out jackknife of the resulting ordering."""
    G = pd.read_csv(f'{OUT}/pseudobulk_groups_tme.tsv', sep='\t')
    SUM = np.load(f'{OUT}/pseudobulk_sum_tme.npy')
    pat = G.group.str.split('|').str[0].values
    st = G.group.str.split('|').str[1].values
    nc = G.n_cells.values
    states = list(S2P)

    rowof = {s: np.flatnonzero(st == s) for s in states}
    tot = {s: SUM[rowof[s]].sum(0) for s in states}          # gene sums per state, all genes
    totn = {s: nc[rowof[s]].sum() for s in states}

    def profiles(sts, drop=None, cols=None):
        """log mean profile per state in sts, optionally dropping one patient's rows.

        Written as a subtraction from the state's total rather than a re-reduction, so a
        leave-one-patient-out pass costs only that patient's pseudobulk rows."""
        M = np.zeros((len(sts), SUM.shape[1] if cols is None else len(cols)))
        for i, s in enumerate(sts):
            t = tot[s] if cols is None else tot[s][cols]
            n = totn[s]
            if drop is not None:
                rk = rowof[s][pat[rowof[s]] == drop]
                if len(rk):
                    t = t - (SUM[rk].sum(0) if cols is None else SUM[np.ix_(rk, cols)].sum(0))
                    n = n - nc[rk].sum()
            M[i] = np.log1p(t / max(n, 1)) if n > 0 else np.nan
        return pd.DataFrame(M, index=sts, columns=cols if cols is not None else None)

    M = profiles(states)
    out, sup, psup = {}, {}, {}
    for comp in C2P:
        # seeded per compartment, so the bootstrap does not depend on the order the
        # compartments happen to be iterated in
        rng = np.random.default_rng([seed, zlib.crc32(comp.encode())])
        ss = [s for s in states if P2C[S2P[s]] == comp]
        if not ss:
            continue
        pops = [p for p in C2P[comp] if any(S2P[q] == p for q in ss)]
        hv = M.loc[ss].var().nlargest(n_hvg).index
        sub = M.loc[ss, hv]
        cent = _centroids(sub, ss, S2P, pops)
        idx = rng.integers(0, len(hv), size=(n_boot, len(hv)))
        # patients contributing cells to this compartment
        cpat = sorted(set(pat[np.isin(st, ss)]))
        cols = np.asarray(hv)
        lopo = {}
        for k in cpat:
            subk = profiles(ss, drop=k, cols=cols)
            lopo[k] = (subk, _centroids(subk, ss, S2P, pops))
        for s in ss:
            v = sub.loc[s].values
            r = {p: float(np.corrcoef(v, cent[p][s])[0, 1])
                 for p in pops if len(cent[p]) and not np.isnan(cent[p][s]).all()}
            out[s] = r
            a = S2P[s]
            if a not in r or len(r) < 2:
                sup[s], psup[s] = {}, {}
                continue
            B = {p: _boot_corr(v, cent[p][s], idx) for p in r}
            sup[s] = {p: float((B[p] > B[a]).mean()) for p in r if p != a}
            hold = {p: [] for p in r if p != a}
            for k in cpat:
                subk, centk = lopo[k]
                vk = subk.loc[s].values
                if np.isnan(vk).any():
                    continue
                ra = np.corrcoef(vk, centk[a][s])[0, 1]
                for p in hold:
                    if np.isnan(centk[p][s]).all():
                        continue
                    hold[p].append(float(np.corrcoef(vk, centk[p][s])[0, 1]) > ra)
            psup[s] = {p: (float(np.mean(h)) if h else np.nan) for p, h in hold.items()}
    return out, sup, psup


if __name__ == '__main__':
    main()
