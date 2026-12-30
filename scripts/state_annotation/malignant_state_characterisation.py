"""Functional characterisation of the 16 malignant states and the NMF meta-programmes.

Pseudobulk  mean normalised expression (expm1 of the atlas log-normalised X, re-logged) per
            patient x state, patients with >= 20 cells in the state. Scores are means of genes
            z-scored across these profiles, so a score is high for this state relative to the other
            malignant states, not an absolute level.
Tests       per state, a one-sample t across its patients of (that patient's score in the state
            minus that patient's mean score over all its states) - paired within patient, so a state
            is not called high because the patients carrying it are unusual. BH FDR across
            states x programmes.

Output (results/v5_states/)
  table_state_programme_scores.tsv  state x reference programme: mean centred score, t, p, FDR
  table_state_annotation.tsv        proposed name per state, with the evidence behind it
  table_state_vs_gavish.tsv         best-matching Gavish pan-cancer MP per state
  table_state_vs_pu.tsv             Pu et al. 2021 PTC phenotype scores per state
  summary.json
"""
import os, json, warnings
import numpy as np, pandas as pd, anndata as ad
from scipy import stats
from statsmodels.stats.multitest import multipletests
warnings.filterwarnings('ignore')

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
OUT = f'{ROOT}/results/v5_states'; os.makedirs(OUT, exist_ok=True)
INP = f'{ROOT}/results/v3_fna/inputs'
MIN_CELLS = 20

SS = json.load(open(f'{INP}/state_signatures.json'))
NM = json.load(open(f'{INP}/state_names.json'))
MPg = json.load(open(f'{ROOT}/results/v3_states/malignant_metaprogrammes.json'))
MPt = pd.read_csv(f'{ROOT}/results/v3_states/table_malignant_metaprogrammes.tsv', sep='\t', index_col=0)
GS = json.load(open(f'{ROOT}/data/processed/gene_sets_used.json'))
HM = json.load(open(f'{ROOT}/data/raw/annotations/MSigDB_Hallmark_2020.json'))
TS = pd.read_csv(f'{ROOT}/results/v3_states/table_states_Malignant.tsv', sep='\t', index_col=0)
ROB = TS[TS.tier.isin(['robust', 'provisional'])].index.tolist()
MPS = MPt[MPt.n_patients >= 3].index.tolist()

# ---------------------------------------------------------------- reference programmes scored per state
# Every programme scored here is a published gene set, used exactly as its source defines it:
# TDS (Agrawal 2014), Reactome R-HSA-209968, Puram 2017 Table S7 top 30, and MSigDB hallmarks.
# No hand-assembled marker panel is scored in this table. "MHC-II antigen presentation" was
# withdrawn with the two Pu et al. sets and "Epithelial / invasive (KRT19/FN1)": it was an HLA
# class II panel assembled here, with no publication or database defining that list.
PROG = {
    'Thyroid differentiation (TDS)':      GS['Thyroid differentiation (TDS)'],
    'Thyroxine biosynthesis (Reactome)':  GS['Thyroxine biosynthesis (Reactome)'],
    'Partial EMT (Puram 2017)':           GS['Partial EMT (Puram 2017)'],
    'E2F targets':                        HM['E2F Targets'],
    'G2-M checkpoint':                    HM['G2-M Checkpoint'],
    'Interferon gamma response':          HM['Interferon Gamma Response'],
    'TNF / NF-kB signalling':             HM['TNF-alpha Signaling via NF-kB'],
    'Hypoxia':                            HM['Hypoxia'],
    'Unfolded protein response':          HM['Unfolded Protein Response'],
    'mTORC1 signalling':                  HM['mTORC1 Signaling'],
    'Glycolysis':                         HM['Glycolysis'],
    'Oxidative phosphorylation':          HM['Oxidative Phosphorylation'],
}
# the eight shown in Fig. 2 (one per biological axis the audit named)
# Every column of Fig. 2f is a published signature reproduced exactly: the TCGA thyroid
# differentiation score, Reactome R-HSA-209968, Puram et al. Table S7, and four MSigDB hallmark sets.
# Programme names are the gene sets themselves, not an interpretation of them: the two cell-cycle
# columns are named for the hallmark sets actually scored (E2F targets, G2-M checkpoint). The former
# "Epithelial / invasive (KRT19/FN1)" programme is gone entirely - no publication defines that gene
# list, so it is no longer scored here and no longer appears in Supplementary Table S7c. The two
# Pu et al. 2021 sets are withdrawn from PROG for the same reason: that paper defines no such gene
# sets, and the lists were assembled from genes it names in passing (3 of 6 and 4 of 6 respectively).
# They are kept in PU below, which exists to compare our states with Pu's described phenotypes and
# where the legend states what the lists are.
PANEL = ['Thyroid differentiation (TDS)', 'Thyroxine biosynthesis (Reactome)',
         'Partial EMT (Puram 2017)', 'E2F targets', 'Interferon gamma response',
         'TNF / NF-kB signalling', 'mTORC1 signalling']

# ---------------------------------------------------------------- patient x state pseudobulk
lab = pd.read_csv(f'{ROOT}/data/processed/v3/state_labels_v3c.tsv.gz', sep='\t', index_col=0)['state_v2']
A = ad.read_h5ad(f'{ROOT}/data/processed/v3/scrna_malignant_v2.h5ad', backed='r')
obs = A.obs[['patient', 'tissue', 'condition', 'subtype', 'call_basis', 'cnv_pos', 'PTC_score', 'TDS_score',
             'expr_thr', 'dataset']].copy()
# the expression rule actually applied: malignant if (PTC score - TDS score) exceeds the 95th percentile of
# that difference among paratumour thyrocytes of the same dataset. Saved so Fig. 2a can draw it.
obs.groupby('dataset', observed=True).expr_thr.first().dropna().rename('expr_threshold').to_frame().to_csv(
    f'{OUT}/table_expression_thresholds.tsv', sep='\t')
obs['state'] = lab.reindex(A.obs_names)
keep = obs.state.isin(ROB).values
grp = (obs.patient.astype(str) + '|' + obs.state.astype(str)).where(keep)
G = pd.Index(sorted(grp.dropna().unique()))
gi = pd.Series(np.arange(len(G)), index=G)
SUM = np.zeros((len(G), A.n_vars)); NC = np.zeros(len(G))
CH = 20000
for st in range(0, A.n_obs, CH):
    en = min(st + CH, A.n_obs)
    m = keep[st:en]
    if not m.any():
        continue
    X = A.X[st:en]
    X = np.expm1(np.asarray(X.todense()) if hasattr(X, 'todense') else np.asarray(X))[m]
    idx = gi[grp.values[st:en][m]].values
    np.add.at(SUM, idx, X)
    np.add.at(NC, idx, 1)
    print('  pseudobulk', en, flush=True)
P = pd.DataFrame(np.log1p(SUM / NC[:, None]), index=G, columns=A.var_names)
P = P[NC >= MIN_CELLS]
meta = pd.DataFrame({'patient': [g.split('|')[0] for g in P.index], 'state': [g.split('|')[1] for g in P.index]}, index=P.index)
print('pseudobulk profiles', P.shape, 'patients', meta.patient.nunique())

z = lambda d: (d - d.mean()) / d.std(ddof=0).replace(0, np.nan)


def score(genes):
    gg = [g for g in genes if g in P.columns and P[g].std() > 0]
    return (z(P[gg]).mean(1) if gg else pd.Series(np.nan, index=P.index)), len(gg)


SC = pd.DataFrame({k: score(v)[0] for k, v in PROG.items()})
NGEN = {k: score(v)[1] for k, v in PROG.items()}
SC = pd.concat([meta, SC], axis=1)
SC.to_csv(f'{OUT}/table_pseudobulk_programme_scores.tsv', sep='\t')

# paired within patient: a patient's score in a state minus that patient's mean over its own states
rows = []
for k in PROG:
    d = SC[['patient', 'state', k]].dropna()
    d['centred'] = d[k] - d.groupby('patient')[k].transform('mean')
    for s, g in d.groupby('state'):
        if len(g) < 3:
            rows.append(dict(state=s, programme=k, n_patients=len(g), mean_centred=g.centred.mean(), t=np.nan, p=np.nan)); continue
        t, p = stats.ttest_1samp(g.centred, 0)
        rows.append(dict(state=s, programme=k, n_patients=len(g), mean_centred=g.centred.mean(), t=t, p=p))
PS = pd.DataFrame(rows)
ok = PS.p.notna()
PS.loc[ok, 'FDR'] = multipletests(PS.loc[ok, 'p'], method='fdr_bh')[1]
PS['genes_found'] = PS.programme.map(NGEN)
PS.to_csv(f'{OUT}/table_state_programme_scores.tsv', sep='\t', index=False)

# ---------------------------------------------------------------- meta-programme annotation
# Not written here any more. This block counted raw gene overlaps against every set in the file,
# withdrawn ones included, with no test and no correction, and MP1's largest overlap was with the
# withdrawn "KRT19/FN1 invasive epithelium" panel - a list assembled for this study, so naming MP1
# from it was circular. The meta-programme names and the evidence behind them now come from
# scripts/state_annotation/metaprogramme_naming.py, which tests published sets only, corrects across them
# and requires a coverage threshold before a set may name a programme.

# ---------------------------------------------------------------- Gavish pan-cancer meta-programmes
GX = pd.read_excel(f'{ROOT}/data/raw/Gavish2023_MPs/41586_2023_6130_MOESM6_ESM.xlsx', sheet_name='Cancer MPs')
GAV = {c.strip(): [x for x in GX[c].dropna().astype(str)] for c in GX.columns}
GSC = pd.DataFrame({k: score(v)[0] for k, v in GAV.items()})
SSC = pd.DataFrame({s: score(SS[s])[0] for s in ROB})
C = pd.concat([SSC, GSC], axis=1).corr().loc[ROB, list(GAV)]
rows = []
for s in ROB:
    sh = pd.Series({k: len(set(SS[s]) & set(v)) for k, v in GAV.items()})
    rows.append(dict(state=s, best_by_correlation=C.loc[s].idxmax(), r=C.loc[s].max(),
                     best_by_overlap=sh.idxmax(), shared_genes=int(sh.max())))
pd.DataFrame(rows).to_csv(f'{OUT}/table_state_vs_gavish.tsv', sep='\t', index=False)

# ---------------------------------------------------------------- Pu et al. 2021 PTC phenotypes
PU = {'Follicular-like (TDS)': GS['Thyroid differentiation (TDS)'],
      'Partial EMT-like (Puram 2017)': GS['Partial EMT (Puram 2017)'],
      'Dedifferentiation-like (Pu 2021)': GS['Dedifferentiation-like (Pu 2021)'],
      'Metallothionein (LN, Pu 2021)': GS['Metallothioneins (LN, Pu 2021)']}
rows = []
for k, v in PU.items():
    d = pd.concat([meta, score(v)[0].rename('s')], axis=1).dropna()
    d['centred'] = d.s - d.groupby('patient').s.transform('mean')
    for s, g in d.groupby('state'):
        rows.append(dict(state=s, phenotype=k, n_patients=len(g), mean_centred=g.centred.mean(),
                         genes_found=score(v)[1]))
PUt = pd.DataFrame(rows)
PUt['best_state_for_phenotype'] = PUt.groupby('phenotype').mean_centred.transform(lambda x: x == x.max())
PUt.to_csv(f'{OUT}/table_state_vs_pu.tsv', sep='\t', index=False)

# ---------------------------------------------------------------- thyrocyte classification provenance (Fig. 2a)
cells = pd.read_parquet(f'{ROOT}/results/v3_figures/data/cells.parquet',
                        columns=['compartment', 'malignant', 'tissue', 'subtype', 'cnv_pos', 'patient', 'sample'])
th = cells[cells.compartment == 'Thyrocyte'].copy()
th['cnvp'] = th.cnv_pos.fillna(False).astype(bool); th['mal'] = th.malignant.astype(bool)
cls = th[th.mal].groupby('tissue', observed=True).agg(n=('mal', 'size'), cnv_pos=('cnvp', 'sum'))
cls['pct_cnv'] = (100 * cls.cnv_pos / cls.n).round(1)
cls.to_csv(f'{OUT}/table_thyrocyte_cnv_by_tissue.tsv', sep='\t')

summary = dict(
    n_states=len(ROB), n_meta_programmes_shown=len(MPS), pseudobulk_profiles=int(len(P)),
    patients=int(meta.patient.nunique()), min_cells_per_profile=MIN_CELLS,
    programmes_tested=len(PROG), programmes_in_figure=PANEL,
    thyrocytes=int(len(th)), malignant_called=int(th.mal.sum()),
    malignant_cnv_supported=int((th.mal & th.cnvp).sum()),
    pct_malignant_cnv_supported=round(100 * (th.mal & th.cnvp).sum() / th.mal.sum(), 1),
    pct_nonmalignant_cnv_supported=round(100 * (~th.mal & th.cnvp).sum() / (~th.mal).sum(), 1),
    patients_with_cnv_support=int(th[th.mal & th.cnvp].patient.nunique()),
    patients_malignant_total=int(th[th.mal].patient.nunique()),
    samples_with_cnv_support=int(th[th.mal & th.cnvp]['sample'].nunique()),
    samples_malignant_total=int(th[th.mal]['sample'].nunique()),
    cnv_support_by_tissue=cls.pct_cnv.to_dict(),
)
json.dump(summary, open(f'{OUT}/summary.json', 'w'), indent=1)
print(json.dumps(summary, indent=1))
