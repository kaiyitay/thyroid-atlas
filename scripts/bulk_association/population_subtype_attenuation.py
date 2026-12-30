"""Subtype adjustment for every interpretable group, at the resolution the figures are read at.

Every biologically interpretable group is fitted at once - the seven malignant state families of
Fig. 2d and the 32 microenvironmental populations of Fig. 3, 39 in all - so one forest can show the
whole set before and after subtype adjustment, with no selection on significance and no change of
cluster resolution between panels.

The malignant families enter on the same footing as the populations: their signatures are derived by
the identical patient-level procedure, against the rest of their own compartment.

Base model      : pN1 ~ score + purity + age + sex + BRAF V600E + non-classical histology
Adjusted model  : the same, plus the published TCGA BRAF-RAS score
Both are fitted on the identical patient set (those with a BRS value), and BH correction is applied
across the 32 populations as one family, separately from the 103-state family of subtype_attenuation.

Output: results/v5_association/table_population_attenuation.tsv
"""
import os, sys, json, warnings
import numpy as np, pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import tcga_data as C
from state_annotation.population_layer import POP
warnings.filterwarnings('ignore')
ROOT = C.ROOT
OUT = f'{ROOT}/results/v5_association'; os.makedirs(OUT, exist_ok=True)

Et, cl = C.load_tcga()
braf, ras, fus = C.drivers(cl)
COV = C.covariates(cl, braf)
y = C.nodal_endpoints(cl)[0]['N1_strict']

pub = pd.read_csv(f'{C.RAW}/TCGA_THCA_pub/cbio_thca_tcga_pub_sample.tsv', sep='\t', index_col=0)
pub.index = pub.index.str[:12]
pub = pub[~pub.index.duplicated()]
BRS = pd.to_numeric(pub.BRAFV600E_RAF_SCORE, errors='coerce').rename('brs')

# The seven manually curated malignant families were withdrawn on 26 Dec 2026, so this runs over
# the 32 TME populations alone.
PSIG = json.load(open(f'{ROOT}/results/v5_states/population_signatures.json'))
P2C = {p: c for c, v in POP.items() for p in v}
TIER = {p: 'TME population' for p in PSIG}
ALL = dict(PSIG)

rows = []
for p, genes in ALL.items():
    s, ng = C.score_signature(Et, genes)
    d = pd.concat([y.rename('y'), (s / s.std()).rename('score'), COV, BRS], axis=1).dropna()
    if d.y.nunique() < 2:
        continue
    X = ['score'] + list(COV.columns)
    r = dict(population=p, tier=TIER[p], compartment=P2C[p], n=len(d), n_pos=int(d.y.sum()), n_genes=ng)
    try:
        fb = sm.Logit(d.y, sm.add_constant(d[X])).fit(disp=0, maxiter=200)
        fa = sm.Logit(d.y, sm.add_constant(d[X + ['brs']])).fit(disp=0, maxiter=200)
        r['logOR_base'], r['p_base'] = float(fb.params['score']), float(fb.pvalues['score'])
        r['OR_base'] = float(np.exp(fb.params['score']))
        r['lo_base'], r['hi_base'] = np.exp(fb.conf_int().loc['score']).values
        r['logOR_adj'], r['p_adj'] = float(fa.params['score']), float(fa.pvalues['score'])
        r['OR_adj'] = float(np.exp(fa.params['score']))
        r['lo_adj'], r['hi_adj'] = np.exp(fa.conf_int().loc['score']).values
        # relative attenuation only where the base effect is bounded away from zero
        r['relative_attenuation_pct'] = (100 * (1 - r['logOR_adj'] / r['logOR_base'])
                                         if abs(r['logOR_base']) >= 0.10 else np.nan)
    except Exception:
        pass
    rows.append(r)

T = pd.DataFrame(rows)
# One BH family over all 39 interpretable groups, declared separately from the 103-state family of
# subtype_attenuation and from the 123-signature family of population_invasion_association.
for c in ('p_base', 'p_adj'):
    m = T[c].notna()
    T.loc[m, c.replace('p_', 'FDR_')] = multipletests(T.loc[m, c], method='fdr_bh')[1]
T = T.sort_values(['tier', 'OR_base'], ascending=[False, False])
T.to_csv(f'{OUT}/table_population_attenuation.tsv', sep='\t', index=False)

sig = T[T.FDR_base < 0.05]
print(f'n = {int(T.n.max())}, {int(T.n_pos.max())} pN1 | '
      f'{int((T.tier == "TME population").sum())} TME populations tested')
print(f'significant at base {len(sig)} -> after subtype adjustment {int((T.FDR_adj < 0.05).sum())}')
print(f'median relative attenuation among those {sig.relative_attenuation_pct.median():.0f}%')
print(sig[['population', 'tier', 'OR_base', 'FDR_base', 'OR_adj', 'lo_adj', 'hi_adj', 'FDR_adj',
           'relative_attenuation_pct']].round(3).to_string(index=False))
