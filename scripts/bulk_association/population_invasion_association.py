"""TCGA associations at both resolutions: the 103 cellular states and the 32 populations.

Two things changed in Fig. 4. First, it uses the primary nodal endpoint (N1_strict) that the rest of
the manuscript uses from nodal_endpoint_definition onward, not the original N1. Second, the broader populations of
Fig. 3 are tested alongside the fine-grained states, so a reader can see whether an
association belongs to one cellular state or is shared across the population that contains it.

Model, endpoints and covariates come from tcga_data, so this is fitted on the same patients as the
rest of v4/v5. Logistic regression of the endpoint on the signature score per SD, adjusted for ABSOLUTE
purity, age, sex, BRAF V600E and non-classical histology.

Multiple-testing families are declared and separate: within each endpoint, one BH family over the 123
fine-grained signatures (103 states + 20 cell-restricted pathways) and one over the 32 populations.
Mixing them would let the coarse tier borrow significance from the fine one.

Output: results/v5_association/
"""
import os, sys, json, warnings
import numpy as np, pandas as pd
import statsmodels.api as sm
from sklearn.metrics import roc_auc_score
from statsmodels.stats.multitest import multipletests
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import tcga_data as C
from state_annotation.population_layer import POP
warnings.filterwarnings('ignore')
ROOT = C.ROOT
# POP_SUFFIX: see population_signatures. unresolved_state_conclusion_sensitivity sets it so an alternative mapping's association results land in
# their own directory and read their own signatures. Empty in every ordinary run.
SFX = os.environ.get('POP_SUFFIX', '')
OUT = f'{ROOT}/results/v5_association{SFX}'; os.makedirs(OUT, exist_ok=True)

Et, cl = C.load_tcga()
braf, ras, fus = C.drivers(cl)
COV = C.covariates(cl, braf)
neps, _ = C.nodal_endpoints(cl)
ENDP = {'N1_strict': neps['N1_strict'], 'N1': neps['N1'], 'ETE': C.ete_endpoints(cl)['ETE']}

sets, tracked, KIND, CMP = C.signature_sets()
SIG = dict(sets['cell_v3c']); SIG.update(tracked)                   # 103 states + 20 pathways
PSIG = json.load(open(f'{ROOT}/results/v5_states/population_signatures{SFX}.json'))
P2C = {p: c for c, v in POP.items() for p in v}
S2P = {s: p for c in POP.values() for p, ss in c.items() for s in ss}
NAMES = json.load(open(f'{ROOT}/results/v3_fna/inputs/state_names.json'))
RAW2NAME = {k: NAMES.get(k, k) for k in NAMES}
NAME2RAW = {v: k for k, v in RAW2NAME.items()}                      # SIG keys are the readable names

# The third tier - the seven manually curated malignant state families, tested as their own BH
# family - was withdrawn on 26 Dec 2026 with the families themselves. The malignant compartment is
# now tested only at the resolution it is defined at, state by state, in the fine tier. Nothing
# else about this script changed; the archived family results are under
# results/v3_figures/superseded/malignant_families_2026-12-26/.
FAM = {}
for k in SIG: FAM[k] = 'fine'
for p in PSIG: FAM[p] = 'population'
ALL = dict(SIG); ALL.update(PSIG)
TIERCMP = dict(CMP); TIERCMP.update({p: P2C[p] for p in PSIG})
TIERKIND = dict(KIND); TIERKIND.update({p: 'population' for p in PSIG})

SCORE = pd.DataFrame({k: C.score_signature(Et, v)[0] for k, v in ALL.items()})
NG = {k: C.score_signature(Et, v)[1] for k, v in ALL.items()}
SCORE.to_csv(f'{OUT}/tcga_scores_states_and_populations.tsv.gz', sep='\t')

rows = []
for ep, y in ENDP.items():
    for k, v in ALL.items():
        s = SCORE[k]
        d = pd.concat([y.rename('y'), (s / s.std()).rename('score'), COV], axis=1).dropna()
        if d.y.nunique() < 2: continue
        r = dict(signature=k, tier=FAM[k], kind=TIERKIND[k], compartment=TIERCMP.get(k, ''),
                 endpoint=ep, n=len(d), n_pos=int(d.y.sum()), n_genes=NG[k],
                 AUROC=roc_auc_score(d.y, d.score))
        try:
            f = sm.Logit(d.y, sm.add_constant(d[['score'] + list(COV.columns)])).fit(disp=0, maxiter=200)
            r['OR'] = float(np.exp(f.params['score']))
            r['lo'], r['hi'] = np.exp(f.conf_int().loc['score']).values
            r['p'] = float(f.pvalues['score'])
        except Exception:
            r['OR'] = r['p'] = np.nan
        rows.append(r)
T = pd.DataFrame(rows)
for ep in ENDP:                                   # BH within endpoint, separately per tier
    for tier in ('fine', 'population'):
        m = (T.endpoint == ep) & (T.tier == tier) & T.p.notna()
        T.loc[m, 'FDR'] = multipletests(T.loc[m, 'p'], method='fdr_bh')[1]
T.to_csv(f'{OUT}/table_association_two_resolutions.tsv', sep='\t', index=False)

# ---- is an association the population's, or one state's? spread of member states within each population
EP0 = 'N1_strict'
fine = T[(T.endpoint == EP0) & (T.tier == 'fine')].set_index('signature')
pop = T[(T.endpoint == EP0) & (T.tier == 'population')].set_index('signature')
cmp_rows = []
for p in PSIG:
    members = [RAW2NAME[s] for s in POP[P2C[p]][p] if RAW2NAME.get(s) in fine.index]
    if not members: continue
    lo = np.log2(fine.loc[members, 'OR'])
    cmp_rows.append(dict(
        population=p, compartment=P2C[p], n_states=len(members),
        pop_log2OR=np.log2(pop.loc[p, 'OR']) if p in pop.index else np.nan,
        pop_FDR=pop.loc[p, 'FDR'] if p in pop.index else np.nan,
        member_mean_log2OR=lo.mean(), member_min_log2OR=lo.min(), member_max_log2OR=lo.max(),
        n_members_sig=int((fine.loc[members, 'FDR'] < 0.05).sum()),
        frac_members_same_sign=float(np.mean(np.sign(lo) == np.sign(lo.mean()))) if len(lo) else np.nan,
        member_states='; '.join(members)))
CMPT = pd.DataFrame(cmp_rows)
CMPT.to_csv(f'{OUT}/table_population_vs_member_states.tsv', sep='\t', index=False)

summ = {}
for ep in ENDP:
    for tier in ('fine', 'population'):
        m = (T.endpoint == ep) & (T.tier == tier)
        summ[f'{ep}|{tier}'] = dict(tested=int(m.sum()), n=int(T.loc[m, 'n'].max()),
                                    n_pos=int(T.loc[m, 'n_pos'].max()),
                                    sig=int((T.loc[m, 'FDR'] < 0.05).sum()))
json.dump(summ, open(f'{OUT}/summary.json', 'w'), indent=1)
print(json.dumps(summ, indent=1))
print('\npopulations significant for', EP0)
print(pop[pop.FDR < 0.05].sort_values('OR', ascending=False)[['compartment', 'OR', 'lo', 'hi', 'FDR']].round(3).to_string())
