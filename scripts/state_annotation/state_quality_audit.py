"""Systematic audit of all atlas states: doublet / cross-lineage contamination / low-quality / technical / dominance flags."""
import os, re, json, pandas as pd
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
D = f'{ROOT}/results/v3_states/annotation'
M = pd.read_csv(f'{D}/panel_mean.tsv', sep='\t', index_col=0); F = pd.read_csv(f'{D}/panel_frac.tsv', sep='\t', index_col=0)
MK = json.load(open(f'{ROOT}/results/v3_states/state_markers_v2.json'))
comps = ['Malignant', 'Malignant_ATC', 'TNK', 'Myeloid', 'B', 'Stroma', 'Endothelial']
T = pd.concat([pd.read_csv(f'{ROOT}/results/v3_states/table_states_{c}.tsv', sep='\t').assign(comp=c) for c in comps]).set_index('state')
LIN = {'T': ['CD3D', 'CD3E', 'CD2'], 'B': ['MS4A1', 'CD79A', 'CD79B'], 'Plasma': ['MZB1', 'JCHAIN'], 'Myeloid': ['LYZ', 'CD14', 'C1QA'],
       'Mast': ['TPSAB1', 'CPA3', 'MS4A2'], 'EC': ['VWF', 'CLDN5', 'EMCN'], 'Fibro': ['COL1A1', 'COL1A2', 'DCN', 'LUM'],
       'Mural': ['RGS5', 'NOTCH3', 'HIGD1B'], 'Thyrocyte': ['TG', 'TPO', 'EPCAM', 'KRT18'], 'RBC': ['HBB', 'HBA1'], 'Platelet': ['PPBP', 'PF4']}
NATIVE = {'Malignant': {'Thyrocyte'}, 'Malignant_ATC': {'Thyrocyte', 'Fibro', 'Mural'}, 'TNK': {'T'}, 'Myeloid': {'Myeloid', 'Mast'},
          'B': {'B', 'Plasma'}, 'Stroma': {'Fibro', 'Mural'}, 'Endothelial': {'EC'}}
L = pd.DataFrame({k: F[[g for g in v if g in F]].mean(1) for k, v in LIN.items()})
LONG = ['MACF1', 'SYNE2', 'AHNAK', 'SRRM2', 'NKTR', 'RNF213', 'DST', 'UTRN']; IEG = ['FOS', 'FOSB', 'JUN', 'IER2', 'EGR1', 'ATF3']
HK = re.compile(r'^(RP[LS]\d|RPLP|EEF1|EEF2|TMSB|ACT[BG]1?$|MT-|UBA52|FAU|TPT1|PFDN5|B2M|FTH1|FTL|PTMA|NACA|EIF[0-9]|TOMM|GAPDH|HMGN|HNRNP|SRSF|MALAT1)')
rows = []
for s in T.index:
    c = T.loc[s, 'comp']; peer = T[T.comp == c]
    r = dict(state=s, comp=c, tier=T.loc[s, 'tier'], n=int(T.loc[s, 'n_cells']))
    r['genes_rel'] = T.loc[s, 'median_genes'] / peer.median_genes.median()
    r['ribo_rel'] = T.loc[s, 'median_ribo'] / peer.median_ribo.median()
    r['dbl_rel'] = T.loc[s, 'median_dbl'] / peer.median_dbl.median()
    r['contam'] = T.loc[s, 'median_contam']; r['top_ds'] = T.loc[s, 'top_dataset_share']; r['top_pt'] = T.loc[s, 'top_patient_share']
    r['n_pt20'] = T.loc[s, 'n_patients_ge20']; r['replicated'] = T.loc[s, 'replicated']
    mk = MK.get(s, [])[:10]; r['n_specific_markers'] = sum(1 for g in mk if not HK.match(g)); r['top_markers'] = ' '.join(mk[:6])
    if s in L.index:
        peerL = L.loc[[x for x in peer.index if x in L.index]]
        foreign = {k: L.loc[s, k] for k in LIN if k not in NATIVE[c]}
        k, v = max(foreign.items(), key=lambda kv: kv[1]); r['foreign_lineage'] = k; r['foreign_frac'] = v
        r['foreign_vs_peers'] = v / (peerL[k].median() + 0.01)
        r['long_score'] = F.loc[s, [g for g in LONG if g in F]].mean(); r['ieg_score'] = F.loc[s, [g for g in IEG if g in F]].mean()
        pl = F.loc[peerL.index, [g for g in LONG if g in F]].mean(1); pi = F.loc[peerL.index, [g for g in IEG if g in F]].mean(1)
        r['long_z'] = (r['long_score'] - pl.mean()) / (pl.std() + 1e-9); r['ieg_z'] = (r['ieg_score'] - pi.mean()) / (pi.std() + 1e-9)
    rows.append(r)
A = pd.DataFrame(rows).set_index('state')
fl = []
for s, r in A.iterrows():
    f = []
    if r.dbl_rel > 1.6 or (r.genes_rel > 1.9 and r.dbl_rel > 1.3): f.append('doublet-like')
    if r.get('foreign_frac', 0) > 0.3 and r.get('foreign_vs_peers', 0) > 3: f.append(f'foreign lineage ({r.foreign_lineage} {r.foreign_frac:.2f})')
    if r.ribo_rel > 1.25 and r.n_specific_markers <= 4: f.append('ribosome-high, few specific markers')
    if r.get('long_z', 0) > 2: f.append('long-transcript-high')
    if r.get('ieg_z', 0) > 2: f.append('IEG-high')
    if r.top_ds > 0.6: f.append(f'dataset-dominated ({r.top_ds:.2f})')
    if r.top_pt > 0.5: f.append(f'patient-dominated ({r.top_pt:.2f})')
    if r.genes_rel < 0.6: f.append('low genes')
    fl.append('; '.join(f))
A['flags'] = fl
A.round(3).to_csv(f'{D}/state_audit.tsv', sep='\t')
pd.set_option('display.width', 250)
print(A[A['flags'] != ''][['comp', 'tier', 'n', 'genes_rel', 'ribo_rel', 'dbl_rel', 'top_ds', 'n_specific_markers', 'flags', 'top_markers']].round(2).to_string())
