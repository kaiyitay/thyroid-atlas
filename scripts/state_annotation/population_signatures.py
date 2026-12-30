"""Top-25 signatures for the 32 biological populations, derived exactly as the state ones.

A population signature has to be the same kind of object as a state signature for the two
resolutions to be comparable, so this repeats the patient-level derivation of
pseudobulk_state_markers with the population as the group instead of the state:
  pseudobulk  mean normalised expression (expm1 of the atlas log-normalised X) per patient x state;
              states are then summed into their population, and into the rest of the compartment
  contrast    per gene, per patient: log2(population + 0.1) - log2(rest of compartment + 0.1);
              moderated t across patients (mean / (sd/sqrt(n) + 0.1)); patients need >= 20 cells in
              both
  markers     top 25 by moderated t among genes with mean difference > 0.5 and mean level >= 0.1
The patient x state sum is cached, so this is the matrix pseudobulk_state_markers builds and the two
derivations agree.

Output: results/v5_states/population_signatures.json and table_population_markers.tsv
"""
import os, sys, json, warnings
import numpy as np, pandas as pd, anndata as ad, scipy.sparse as sp
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from state_annotation.population_layer import POP
warnings.filterwarnings('ignore')
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
OUT = f'{ROOT}/results/v5_states'
# POP_SUFFIX lets unresolved_state_conclusion_sensitivity write an alternative mapping's signatures beside the published ones
# instead of over them. Empty in every ordinary run.
SFX = os.environ.get('POP_SUFFIX', '')
PBD = f'{ROOT}/results/v3_states/pseudobulk_markers'
os.makedirs(OUT, exist_ok=True)

S2P = {s: p for c in POP.values() for p, ss in c.items() for s in ss}
P2C = {p: c for c, v in POP.items() for p in v}
PLIST = [p for c in POP for p in POP[c]]

cells = pd.read_parquet(f'{ROOT}/results/v3_figures/data/cells.parquet',
                        columns=['patient', 'state', 'state_comp'])
A = ad.read_h5ad(f'{ROOT}/data/processed/v3/scrna_atlas_v2.h5ad', backed='r')
obs = cells.reindex(A.obs_names)
keep = obs.state.isin(S2P.keys()).values
grp = (obs.patient.astype(str) + '|' + obs.state.astype(str)).where(keep)
G = pd.Index(sorted(grp.dropna().unique()))
gi = pd.Series(np.arange(len(G)), index=G)
CACHE = f'{OUT}/pseudobulk_sum_tme.npy'

if os.path.exists(CACHE):
    # the cache is addressed by group NAME, not by position: a mapping that drops a state (unresolved_state_conclusion_sensitivity's
    # exclusion scenario) gives a shorter G, and taking the rows positionally would silently
    # misalign every patient x state profile
    _gl = pd.read_csv(f'{OUT}/pseudobulk_groups_tme.tsv', sep='\t').set_index('group')
    _pos = _gl.index.get_indexer(G)
    assert (_pos >= 0).all(), 'the pseudobulk cache does not hold every patient x state group'
    SUM = np.load(CACHE)[_pos]
    NC = _gl.n_cells.reindex(G).values
else:
    SUM = np.zeros((len(G), A.n_vars), dtype=np.float64); NC = np.zeros(len(G))
    CH = 40000
    for st in range(0, A.n_obs, CH):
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
    np.save(CACHE, SUM)
    pd.DataFrame({'group': G, 'n_cells': NC}).to_csv(f'{OUT}/pseudobulk_groups_tme.tsv', sep='\t', index=False)

genes = pd.Index(A.var_names)
pb_pat = pd.Index(G.str.split('|').str[0]); pb_state = pd.Index(G.str.split('|').str[1])
pb_pop = pd.Index([S2P[s] for s in pb_state]); pb_comp = pd.Index([P2C[p] for p in pb_pop])
STRESS = {'MALAT1', 'NEAT1'} | {g for g in genes if g.startswith(('MT-', 'RPL', 'RPS', 'HSP'))}

rows, SIG = [], {}
for p in PLIST:
    comp = P2C[p]
    inp = np.asarray(pb_pop == p); inc = np.asarray(pb_comp == comp)
    pats = sorted({q for q in pb_pat[inp & (NC >= 20)]})
    use = []
    for q in pats:
        same_pat = np.asarray(pb_pat == q)
        a = inp & same_pat
        b = inc & ~inp & same_pat
        na, nb = NC[a].sum(), NC[b].sum()
        if na < 20 or nb < 20: continue
        use.append((SUM[a].sum(0) / na, SUM[b].sum(0) / nb))
    if len(use) < 3:
        rows.append(dict(population=p, compartment=comp, n_patients=len(use), note='too few patients'))
        continue
    d = np.array([np.log2(a + 0.1) - np.log2(b + 0.1) for a, b in use])
    lvl = np.array([a for a, _ in use]).mean(0)
    t = d.mean(0) / (d.std(0, ddof=1) / np.sqrt(len(d)) + 0.1)
    ok = (d.mean(0) > 0.5) & (lvl >= 0.1) & ~genes.isin(STRESS)
    order = np.argsort(-np.where(ok, t, -np.inf))[:25]
    sel = [genes[i] for i in order if ok[i]]
    SIG[p] = sel
    rows.append(dict(population=p, compartment=comp, n_patients=len(use), n_states=len(POP[comp][p]),
                     n_genes=len(sel), markers=','.join(sel)))
json.dump(SIG, open(f'{OUT}/population_signatures{SFX}.json', 'w'), indent=1)
pd.DataFrame(rows).to_csv(f'{OUT}/table_population_markers{SFX}.tsv', sep='\t', index=False)
print('populations with a signature', len(SIG), 'of', len(PLIST))
print('median genes', int(np.median([len(v) for v in SIG.values()])))
for p in PLIST[:6]:
    if p in SIG: print(f'  {p:<26} {", ".join(SIG[p][:8])}')
