"""Patient-level marker selection for the 103 states.

The canonical top-25 markers come from cell-level Wilcoxon tests, which can be driven by a few
cell-rich patients. Markers are re-selected here from patient-level pseudobulk contrasts and
compared with the originals:
  pseudobulk  mean normalised expression (expm1 of the atlas log-normalised X) per patient x state
              and per patient x rest-of-compartment, using patients with >= 20 cells in both
  contrast    per gene, per patient: log2(state + 0.1) - log2(rest + 0.1); moderated t across
              patients (mean / (sd/sqrt(n) + 0.1)); states with < 3 such patients keep their
              original markers
  markers     top 25 by moderated t among genes with mean difference > 0.5 and mean state level
              >= 0.1
Comparisons: overlap with the original 25; correlation of the two signature scores in TCGA; N1/ETE
base-model odds ratios (as state_invasion_association) with old and new signatures.

Output: results/v3_states/pseudobulk_markers/
"""
import os, sys, json, warnings
import numpy as np, pandas as pd, anndata as ad, scipy.sparse as sp
import statsmodels.api as sm
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
from utils.discovery_inputs import load_discovery_inputs, score
OUT = f'{ROOT}/results/v3_states/pseudobulk_markers'; os.makedirs(OUT, exist_ok=True)
INP = f'{ROOT}/results/v3_fna/inputs'
SS = json.load(open(f'{INP}/state_signatures.json')); SC = json.load(open(f'{INP}/state_compartment.json'))
NM = json.load(open(f'{INP}/state_names.json'))

cells = pd.read_parquet(f'{ROOT}/results/v3_figures/data/cells.parquet', columns=['patient', 'state', 'state_comp'])
A = ad.read_h5ad(f'{ROOT}/data/processed/v3/scrna_atlas_v2.h5ad', backed='r')
obs = cells.reindex(A.obs_names)
keep = obs.state.isin(SS.keys()).values
grp = (obs.patient.astype(str) + '|' + obs.state.astype(str)).where(keep)
G = pd.Index(sorted(grp.dropna().unique()))
gi = pd.Series(np.arange(len(G)), index=G)
SUM = np.zeros((len(G), A.n_vars), dtype=np.float64); NC = np.zeros(len(G))
CH = 40000
PRE = os.path.exists(f'{OUT}/pseudobulk_sum.npy')
if PRE:
    SUM = np.load(f'{OUT}/pseudobulk_sum.npy'); NC = pd.read_csv(f'{OUT}/pseudobulk_groups.tsv', sep='\t').set_index('group').n_cells.reindex(G).values
for st in (range(0, A.n_obs, CH) if not PRE else []):
    en = min(st + CH, A.n_obs)
    m = keep[st:en]
    if not m.any(): continue
    X = A.X[st:en]
    X = X[m] if sp.issparse(X) else sp.csr_matrix(X[m])
    X = X.tocsr(); X.data = np.expm1(X.data)
    gidx = gi[grp.values[st:en][m]].values
    I = sp.csr_matrix((np.ones(len(gidx)), (gidx, np.arange(len(gidx)))), shape=(len(G), len(gidx)))
    SUM += (I @ X).toarray(); NC += np.bincount(gidx, minlength=len(G))
    print(f'{en:,}/{A.n_obs:,}', flush=True)
genes = A.var_names
CLU = cells.dropna(subset=['state']).drop_duplicates('state').set_index('state').state_comp.astype(str).to_dict()
pb_pat = G.str.split('|').str[0]; pb_state = G.str.split('|').str[1]
np.save(f'{OUT}/pseudobulk_sum.npy', SUM); pd.DataFrame({'group': G, 'n_cells': NC}).to_csv(f'{OUT}/pseudobulk_groups.tsv', sep='\t', index=False)

rows, NEW = [], {}
for s in SS:
    comp = SC[s]; same = [x for x in SS if CLU[x] == CLU[s]]          # reference = the clustering compartment, as for the original markers
    pats = sorted(set(pb_pat[(pb_state == s) & (NC >= 20)]))
    diffs, lev = [], []
    for p in pats:
        i_s = gi[f'{p}|{s}']
        rest = [gi[f'{p}|{x}'] for x in same if x != s and f'{p}|{x}' in gi.index]
        n_rest = NC[rest].sum() if rest else 0
        if n_rest < 20: continue
        mu_s = SUM[i_s] / NC[i_s]; mu_r = SUM[rest].sum(0) / n_rest
        diffs.append(np.log2(mu_s + 0.1) - np.log2(mu_r + 0.1)); lev.append(mu_s)
    r = dict(state=s, state_name=NM.get(s, s), compartment=comp, patients_used=len(diffs))
    if len(diffs) < 3:
        NEW[s] = SS[s]; r.update(new_markers='(kept original: < 3 patients)', overlap_with_original=25); rows.append(r); continue
    D = np.array(diffs); L = np.array(lev)
    mt = D.mean(0) / (D.std(0, ddof=1) / np.sqrt(len(D)) + 0.1)
    ok = (D.mean(0) > 0.5) & (L.mean(0) >= 0.1)
    order = np.argsort(-np.where(ok, mt, -np.inf))[:25]
    new = [genes[i] for i in order if ok[i]]
    NEW[s] = new
    r.update(new_markers=', '.join(new), overlap_with_original=len(set(new) & set(SS[s])),
             original_markers_with_patient_support=int(sum(1 for g_ in SS[s] if g_ in genes and mt[genes.get_loc(g_)] > 2)))
    rows.append(r)
R = pd.DataFrame(rows).set_index('state')
json.dump(NEW, open(f'{OUT}/state_signatures_pseudobulk.json', 'w'), indent=1)

# ---- TCGA: old vs new signatures
D = load_discovery_inputs()
Et, COV, ENDP_T = D.Et, D.COV, D.ENDP_T
for s in SS:
    so, sn = score(Et, SS[s])[0], score(Et, NEW[s])[0]
    R.loc[s, 'r_scores_TCGA'] = float(np.corrcoef(so, sn)[0, 1])
    for tag, sv in (('original', so), ('pseudobulk', sn)):
        for ep in ('N1', 'ETE'):
            d = pd.concat([ENDP_T[ep].rename('y'), (sv / sv.std()).rename('score'), COV], axis=1).dropna()
            f = sm.Logit(d.y, sm.add_constant(d.drop(columns='y'))).fit(disp=0)
            R.loc[s, f'OR_{ep}_{tag}'] = float(np.exp(f.params['score'])); R.loc[s, f'p_{ep}_{tag}'] = float(f.pvalues['score'])
from statsmodels.stats.multitest import multipletests
for tag in ('original', 'pseudobulk'):
    for ep in ('N1', 'ETE'):
        R[f'FDR_{ep}_{tag}'] = multipletests(R[f'p_{ep}_{tag}'], method='fdr_bh')[1]
R.to_csv(f'{OUT}/table_pseudobulk_markers.tsv', sep='\t')
tested = R[R.patients_used >= 3]
summ = {'states': len(R), 'states_with_>=3_patients': len(tested),
        'median_overlap_of_25': float(tested.overlap_with_original.median()),
        'median_r_scores_TCGA': float(R.r_scores_TCGA.median()),
        'states_r_below_0.8': R.index[R.r_scores_TCGA < 0.8].tolist(),
        'r_logOR_N1_old_vs_new': float(np.corrcoef(np.log(R.OR_N1_original), np.log(R.OR_N1_pseudobulk))[0, 1]),
        'N1_FDR05_original': int((R.FDR_N1_original < 0.05).sum()), 'N1_FDR05_pseudobulk': int((R.FDR_N1_pseudobulk < 0.05).sum()),
        'N1_FDR05_both': int(((R.FDR_N1_original < 0.05) & (R.FDR_N1_pseudobulk < 0.05)).sum()),
        'N1_direction_agree': int((np.sign(np.log(R.OR_N1_original)) == np.sign(np.log(R.OR_N1_pseudobulk))).sum())}
json.dump(summ, open(f'{OUT}/summary.json', 'w'), indent=1, default=str); print(json.dumps(summ, indent=1, default=str))
