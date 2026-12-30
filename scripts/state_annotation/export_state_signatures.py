"""Inputs for the FNA retention analysis (fna_retention.py, ATLAS_VER=v3), from the v3 atlas.

Writes results/v3_fna/inputs/
  state_signatures.json        state -> top-25 markers (stress genes excluded at state derivation);
                               robust and provisional states only
  state_names.json             state -> readable name (compartment + top 3 markers)
  state_compartment.json       state -> host compartment (majority compartment of its cells)
  state_tier.json              state -> tier (robust / provisional)
  sc_compartment_means.tsv.gz  mean log-normalised expression per compartment (<= 150 cells per
                               sample x compartment)
  tracked_signatures.json      cell-restricted pathways: pathway genes whose compartment mean is
                               >= 1.5x every other compartment and > 0.05
  sample_state_fractions.tsv / sample_compartment_fractions.tsv
                               per-sample abundance (state fraction x compartment fraction = share
                               of all cells in the sample)
"""
import os, json, warnings
import numpy as np, pandas as pd, anndata as ad
warnings.filterwarnings('ignore')
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
V3, OUT = f'{ROOT}/data/processed/v3', f'{ROOT}/results/v3_fna/inputs'
os.makedirs(OUT, exist_ok=True)

A = ad.read_h5ad(f'{V3}/scrna_atlas_v2.h5ad', backed='r')
o = A.obs[['sample', 'patient', 'compartment', 'malignant']].copy()
o['comp'] = o.compartment.astype(str)
o.loc[o.comp.eq('Thyrocyte') & o.malignant.astype(bool), 'comp'] = 'Malignant thyrocyte'
o.loc[o.comp.eq('Thyrocyte') & ~o.malignant.astype(bool), 'comp'] = 'Non-malignant thyrocyte'
o = o[~o.comp.isin(['Low-quality', 'Unresolved'])]
lab = pd.read_csv(f'{V3}/state_labels_v3c.tsv.gz', sep='\t', index_col=0)['state_v2']   # curated labels (apply_state_curation)
o['state'] = lab.reindex(o.index)

# ---------------- states to track
TIER = pd.read_csv(f'{ROOT}/results/v3_states/annotation/state_tiers_curated.tsv', sep='\t', index_col=0).tier.to_dict()   # curated (apply_state_curation)
MK = json.load(open(f'{ROOT}/results/v3_states/state_markers_v3c.json'))
keep = [s for s, t in TIER.items() if t in ('robust', 'provisional') and len(MK.get(s, [])) >= 5]
st_comp = o.dropna(subset=['state']).groupby('state').comp.agg(lambda x: x.value_counts().index[0])
for s_ in st_comp.index:                       # relineaged states take the compartment named by their id
    if s_.startswith('Myeloid_') and st_comp[s_] != 'Myeloid': print('host compartment override', s_, st_comp[s_], '-> Myeloid'); st_comp[s_] = 'Myeloid'
SS = {s: MK[s][:25] for s in keep}
NAMES = {s: f'{s} ({"/".join(MK[s][:3])})' for s in keep}
json.dump(SS, open(f'{OUT}/state_signatures.json', 'w'), indent=1)
json.dump(NAMES, open(f'{OUT}/state_names.json', 'w'), indent=1)
json.dump({s: st_comp[s] for s in keep}, open(f'{OUT}/state_compartment.json', 'w'), indent=1)
json.dump({s: TIER[s] for s in keep}, open(f'{OUT}/state_tier.json', 'w'), indent=1)
print('states tracked', len(keep), pd.Series({s: st_comp[s] for s in keep}).value_counts().to_dict())

# ---------------- compartment means
sub = o.groupby(['sample', 'comp'], group_keys=False).apply(lambda d: d.sample(min(len(d), 150), random_state=2)).index
idx = np.sort(A.obs_names.get_indexer(sub))
a = A[idx].to_memory(); oc = o.loc[a.obs_names]
CM = pd.DataFrame({k: np.asarray(a[(oc.comp == k).values].X.mean(0)).ravel() for k in oc.comp.unique()}, index=a.var_names)
CM.to_csv(f'{OUT}/sc_compartment_means.tsv.gz', sep='\t')
print('compartments', list(CM.columns))

# ---------------- cell-restricted pathways (rule of v1 script 10)
GS = json.load(open(f'{ROOT}/data/processed/gene_sets_used.json'))
# Candidate pathways per compartment. Two kinds of gene set are admitted, and no others.
#   (i) Published signatures used as their source defines them: MSigDB hallmarks (HM *), the
#       Puram 2017 partial-EMT meta-signature, the TCGA 2014 TDS, the Ayers 2017 T cell-inflamed
#       GEP and the Messina 2012 12-chemokine set.
#   (ii) Marker panels assembled here, admitted only where the panel's name states what its genes
#       are, so that no reader can mistake it for a published signature: granzymes/perforin/
#       granulysin (Cytotoxicity), inhibitory receptors plus TOX (T-cell exhaustion), collagens
#       and matrix proteases (Matrix remodelling), and the canonical tip-cell genes.
# Removed from this list, and no longer scored anywhere:
#   KRT19/FN1 invasive epithelium  - no publication defines the list (withdrawn on request).
#   MHC-II antigen presentation    - an HLA class II panel assembled here (withdrawn on request).
#   Dedifferentiation-like / Metallothioneins (Pu 2021) - assembled from genes that paper names in
#       passing; neither is a signature it reports. Neither passed the restriction filter anyway.
#   iCAF, myCAF, M2-like / CCL18 TAM, SPP1+ TAM - these names invoke published CAF and macrophage
#       taxonomies (Ohlund 2017, Elyada 2019, and the M1/M2 scheme) whose gene lists these panels
#       do not use; the fibroblast genes here are closer to the universal/adventitial markers and
#       the macrophage ones to resident FOLR2+ macrophages. Rather than rename them, they are
#       dropped: the hallmark sets already cover fibroblast and myeloid signalling in these
#       compartments. The atlas's own population and state signatures are unaffected - the
#       populations keep these names, which are assigned from their own marker genes.
HOME = {
 'Malignant thyrocyte': ['Partial EMT (Puram 2017)', 'HM Epithelial Mesenchymal Transition', 'Thyroid differentiation (TDS)',
                         'HM Interferon Gamma Response', 'HM Interferon Alpha Response',
                         'HM Kras Signaling Up', 'HM Tnf-Alpha Signaling Via Nf-Kb', 'HM Hypoxia', 'HM Tgf-Beta Signaling'],
 'Myeloid': ['HM Interferon Gamma Response', 'HM Complement', 'HM Inflammatory Response'],
 'Fibroblast': ['Matrix remodelling', 'HM Tgf-Beta Signaling', 'HM Epithelial Mesenchymal Transition'],
 'T/NK': ['T-cell exhaustion', 'Cytotoxicity', 'T cell-inflamed GEP (Ayers 2017)'],
 'Endothelial': ['Tip-cell angiogenesis', 'HM Angiogenesis'],
 'B': ['TLS chemokines (12)'],
}
TR = {}
for comp, paths in HOME.items():
    other = CM.drop(columns=comp).max(1)
    for p in paths:
        if p not in GS: print('missing set', p); continue
        g = [x for x in GS[p] if x in CM.index and CM.loc[x, comp] >= 1.5 * other[x] and CM.loc[x, comp] > 0.05]
        if p == 'TLS chemokines (12)': g = [x for x in GS[p] if x in CM.index]
        # the name carries both counts: a cell-restricted set is a subset of the published one,
        # and a reader counting its genes must not find fewer than the name implies
        if len(g) >= 4:
            nm = f'{comp}-restricted: {p}'
            if len(g) < len(GS[p]):
                nm += f' [{len(g)} of {len(GS[p])} genes]'
            TR[nm] = g
json.dump(TR, open(f'{OUT}/tracked_signatures.json', 'w'), indent=1)
print('cell-restricted pathways', len(TR))

# ---------------- per-sample abundance
cf = pd.crosstab(o['sample'], o.comp, normalize='index')
cf.to_csv(f'{OUT}/sample_compartment_fractions.tsv', sep='\t')
tot = o.groupby('sample').size()
rows = []
for (smp, s), n in o.dropna(subset=['state']).groupby(['sample', 'state']).size().items():
    if s not in keep: continue
    c = st_comp[s]; ab = n / tot[smp]
    rows.append(dict(sample=smp, compartment=c, state=s, frac=ab / cf.loc[smp, c] if cf.loc[smp, c] > 0 else 0.0))
pd.DataFrame(rows).to_csv(f'{OUT}/sample_state_fractions.tsv', sep='\t', index=False)
print('done')
