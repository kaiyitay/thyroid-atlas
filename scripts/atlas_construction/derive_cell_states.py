"""Cell states, re-derived within each compartment, with reproducibility tests.

Compartments: malignant thyrocytes, fibroblast + pericyte/SMC, myeloid, endothelial, T/NK, B + plasma.
  1.  HVGs per compartment (seurat_v3, batch_key=sample), PCA, Harmony on sample.
  2.  Leiden 2.0, then merge clusters not reproducibly distinct across patients: patient-level
      pseudobulk, >= 10 genes with paired log2FC > 1, consistent sign in >= 80% of patients,
      FDR < 0.05 (merge_states). Resolution-by-stability was rejected: subsample ARI too noisy.
  2b. STRESS genes excluded from features, merge test and markers; scored per cell instead.
  3.  Markers by Wilcoxon; markers only, no between-condition inference.
  4.  Tiers, against the compartment: low-quality (genes < 0.6x, ambient-dominated, or ribosome
      > 2x with genes < 0.8x) / robust / provisional (robust but > 60% of cells from one dataset
      or > 50% from one patient) / not robust.
  4b. Recurrence: >= 3 patients and >= 2 datasets, each with >= 20 cells.
  5.  Leave-one-dataset-out replication: markers derived without dataset d, cells in d clustered
      independently; replicated in d if a held-out cluster of >= 20 cells is recognised with
      AUROC >= 0.8 against the rest of the compartment in d.
Malignant thyrocytes also get per-sample NMF programmes collapsed into meta-programmes (Gavish
et al. 2023, Nature), which do not depend on cross-patient integration.
"""
import os, sys, json, warnings
import numpy as np, pandas as pd, scanpy as sc, harmonypy, matplotlib
from sklearn.metrics import adjusted_rand_score, roc_auc_score
from sklearn.decomposition import NMF
matplotlib.use('Agg')
import matplotlib.pyplot as plt
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
from utils.gene_lists import EXCLUDED_PATTERN, SEX, STRESS
VER = os.environ.get('ATLAS_VER', 'v3')     # v2 = original 4 datasets; v3 = expanded atlas
ANN = 'sample_annotation.tsv' if VER == 'v2' else 'sample_annotation_v3.tsv'
V2, OUT = f'{ROOT}/data/processed/{VER}', f'{ROOT}/results/{VER}_states'
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(4)
A = sc.read_h5ad(f'{V2}/scrna_atlas_v2.h5ad')
BADG0 = A.var_names.str.match(EXCLUDED_PATTERN) | A.var_names.isin(SEX)
# dissociation / stress-response genes (core of van den Brink et al. 2017 Nat Methods, plus heat-shock and
# immediate-early genes): their level reflects tissue handling and differs by lab and tissue type, so they are
# EXCLUDED from clustering features, the merge test and state markers, and scored separately per cell (stress_score)
BADG = BADG0 | A.var_names.isin(STRESS)
print('stress genes excluded from clustering/markers:', int(A.var_names.isin(STRESS).sum()))
sc.tl.score_genes(A, [g for g in STRESS if g in A.var_names], score_name='stress_score', random_state=0)
cond = A.obs.condition.astype(str) if 'condition' in A.obs else pd.Series('PTC', index=A.obs_names)
treated = A.obs.treated.astype(str).eq('True') if 'treated' in A.obs else pd.Series(False, index=A.obs_names)
pooled = A.obs.pooled.astype(str).eq('True') if 'pooled' in A.obs else pd.Series(False, index=A.obs_names)
# malignant states are derived in untreated PTC only (ATC and pre-treated tumours analysed separately and
# projected onto PTC states afterwards); TME states use all samples, with condition composition reported
ptc_core = (cond.isin(['PTC']) & ~treated & ~pooled).values
COMP = {'Malignant': A.obs.malignant.values & ptc_core,
        'Malignant_ATC': A.obs.malignant.values & cond.eq('ATC').values,
        'Stroma': A.obs.compartment.isin(['Fibroblast', 'Pericyte/SMC']).values,
        'Myeloid': A.obs.compartment.isin(['Myeloid', 'Mast', 'pDC']).values,
        'Endothelial': (A.obs.compartment == 'Endothelial').values,
        'TNK': (A.obs.compartment == 'T/NK').values,
        'B': A.obs.compartment.isin(['B', 'Plasma']).values}
COMP = {k: v & (A.obs.compartment_flag != 'mixed/low-confidence').values for k, v in COMP.items()}
ONLY = os.environ.get('ONLY_COMP')            # test mode: one compartment, outputs to TEST_OUT, nothing else written
if ONLY:
    COMP = {ONLY: COMP[ONLY]}; OUT = os.environ['TEST_OUT']; os.makedirs(OUT, exist_ok=True)


def embed(a, n_hvg=2000, npc=30):
    vc = a.obs['sample'].astype(str).value_counts()
    a.obs['hvg_batch'] = a.obs['sample'].astype(str).where(a.obs['sample'].astype(str).map(vc) >= 50, 'pooled_small').astype('category')
    try:
        sc.pp.highly_variable_genes(a, n_top_genes=n_hvg, flavor='seurat_v3', layer='counts', batch_key='hvg_batch', subset=False)
    except ValueError:   # loess singularity in a tiny batch -> dispersion-based HVGs on log data
        sc.pp.highly_variable_genes(a, n_top_genes=n_hvg, flavor='seurat', batch_key='hvg_batch', subset=False)
    h = a.var.highly_variable & ~BADG[np.isin(A.var_names, a.var_names)] if False else a.var.highly_variable & ~a.var_names.isin(A.var_names[BADG])
    H = a[:, h].copy(); sc.pp.scale(H, max_value=10); sc.tl.pca(H, n_comps=npc, random_state=0)
    nb = a.obs['sample'].value_counts()
    keys = ['sample'] if (nb >= 10).sum() > 1 else None
    if keys:
        Z = np.asarray(harmonypy.run_harmony(H.obsm['X_pca'], a.obs, keys, max_iter_harmony=30, verbose=False).Z_corr)
        return Z if Z.shape[0] == a.n_obs else Z.T
    return H.obsm['X_pca']


def cluster(a, rep, res, seed=0):
    sc.pp.neighbors(a, use_rep=rep, n_neighbors=15, random_state=seed)
    sc.tl.leiden(a, resolution=res, key_added='tmp', flavor='igraph', n_iterations=2, random_state=seed)
    return a.obs['tmp'].astype(str).values


def markers(a, key, n=25, exclude=None):
    vc = a.obs[key].astype(str).value_counts()
    grp = [g for g in vc.index if vc[g] >= 10]
    if len(grp) < 2: return {}
    a.obs[key] = a.obs[key].astype(str).astype('category')
    sc.tl.rank_genes_groups(a, key, groups=grp, reference='rest', method='wilcoxon', n_genes=200, pts=True)
    df = sc.get.rank_genes_groups_df(a, None)
    df = df[(df.pvals_adj < 0.01) & (df.logfoldchanges > 0.5) & ~df.names.isin(A.var_names[BADG])]
    if 'pct_nz_group' in df: df = df[df.pct_nz_group >= 0.2]
    return {g: d.names.head(n).tolist() for g, d in df.groupby('group')}


SUBCLUSTER = {'TNK'}


def pick_res(a, name, grid=(0.2, 0.4, 0.6, 0.8, 1.0, 1.4)):
    """most stable resolution (finest within 0.02 of the max median ARI over 10 x 80% subsamples)"""
    sub = rng.choice(a.n_obs, min(a.n_obs, 25000), replace=False)
    s = a[sub].copy(); stab = []
    for res in grid:
        full = cluster(s, 'X_c', res)
        aris = []
        for b in range(10):
            ii = rng.choice(s.n_obs, int(0.8 * s.n_obs), replace=False)
            t = s[ii].copy(); lab_b = cluster(t, 'X_c', res, seed=b + 1)
            aris.append(adjusted_rand_score(full[ii], lab_b))
        stab.append(dict(compartment=name, resolution=res, n_clusters=len(set(full)), median_ARI=np.median(aris), min_ARI=np.min(aris)))
    st = pd.DataFrame(stab); print(st.round(3).to_string(index=False), flush=True)
    return st[st.median_ARI >= st.median_ARI.max() - 0.02].resolution.max(), st


MIN_CELLS, MIN_PAT, LFC, MIN_DE, CONSIST = 20, 3, 1.0, 10, 0.8


def merge_states(a, comp, res=2.0):
    """Over-cluster, then merge clusters that are not reproducibly distinct across patients.
    1. Leiden at a deliberately high resolution (2.0) on the compartment embedding
    2. clusters with < 30 cells join the nearest cluster (embedding centroid)
    3. iteratively, the most similar pair of clusters (smallest embedding-centroid distance) is tested with PATIENT-LEVEL pseudobulk:
       for every patient with >= 20 cells in both clusters, log2(CPM+1) of summed counts; a gene separates the pair
       if mean paired log2FC > 1, the sign agrees in >= 80% of patients and the paired t-test BH-FDR < 0.05.
       Pairs with >= 3 shared patients and >= 10 separating genes are DISTINCT; otherwise they are merged.
       Pairs with < 3 shared patients are compared unpaired (Welch t, >= 3 patients per cluster); a cluster
       present in < 3 patients cannot be shown to be a recurrent state and is merged into its nearest neighbour.
    4. repeat until every remaining pair of neighbouring clusters has been shown distinct.
    Pseudobulks and centroids are additive, so merging is exact and cheap."""
    from scipy import stats
    from scipy.sparse import csr_matrix
    from statsmodels.stats.multitest import multipletests
    lab = cluster(a, 'X_c', res)
    cl = pd.Series(lab, index=a.obs_names).astype(str)
    Z = a.obsm['X_c']
    C = a.layers['counts'] if 'counts' in a.layers else a.X
    C = csr_matrix(C)
    genes_ok = ~a.var_names.isin(A.var_names[BADG])
    pats = a.obs.patient.astype(str).values
    # pseudobulk per (cluster, patient), embedding sums per cluster
    def build(cl):
        key = cl.values + '||' + pats
        u, inv = np.unique(key, return_inverse=True)
        Mi = csr_matrix((np.ones(len(inv)), (inv, np.arange(len(inv)))), shape=(len(u), len(inv)))
        S = np.asarray((Mi @ C[:, np.where(genes_ok)[0]]).todense(), dtype=np.float32)
        n = np.asarray(Mi.sum(1)).ravel()
        PB = {}
        for k, s_, nn in zip(u, S, n):
            c, p = k.split('||'); PB.setdefault(c, {})[p] = [s_, nn]
        cen = {c: Z[(cl == c).values].sum(0) for c in cl.unique()}
        size = cl.value_counts().to_dict()
        return PB, cen, size
    PB, cen, size = build(cl)
    def lcpm(v): return np.log2(v / max(v.sum(), 1) * 1e6 + 1)
    def corr(c1, c2): return -float(np.linalg.norm(cen[c1] / size[c1] - cen[c2] / size[c2]))   # similarity = -centroid distance
    def do_merge(c1, c2):
        for p, (s_, nn) in PB.pop(c2).items():
            if p in PB[c1]: PB[c1][p][0] = PB[c1][p][0] + s_; PB[c1][p][1] += nn
            else: PB[c1][p] = [s_, nn]
        cen[c1] = cen[c1] + cen.pop(c2); size[c1] += size.pop(c2)
        cl[cl == c2] = c1
    def nearest(c):
        return max((x for x in size if x != c), key=lambda x: corr(c, x))
    log = []
    for c in sorted([c for c in size if size[c] < 30], key=lambda c: size[c]):   # tiny clusters
        if c in size and size[c] < 30 and len(size) > 1:
            t = nearest(c); log.append(dict(a=t, b=c, test='tiny cluster', n_patients=0, n_de=0, merged=True)); do_merge(t, c)
    def npat(c): return [p for p, (s_, nn) in PB[c].items() if nn >= MIN_CELLS]
    for c in sorted(size, key=lambda c: size[c]):                                  # patient-specific clusters
        if c in size and len(npat(c)) < MIN_PAT and len(size) > 1:
            t = nearest(c); log.append(dict(a=t, b=c, test='< 3 patients', n_patients=len(npat(c)), n_de=0, merged=True)); do_merge(t, c)
    distinct = set()
    while len(size) > 1:
        pairs = sorted(((corr(x, y), x, y) for i, x in enumerate(size) for y in list(size)[i + 1:]
                        if frozenset((x, y)) not in distinct), reverse=True)
        # only neighbouring pairs need testing: each cluster's 3 most similar partners
        near = {c: set(sorted((x for x in size if x != c), key=lambda x: -corr(c, x))[:3]) for c in size}
        pairs = [t for t in pairs if t[2] in near[t[1]] or t[1] in near[t[2]]]
        if not pairs: break
        merged_any = False
        for r, x, y in pairs:
            shared = [p for p in PB[x] if p in PB[y] and PB[x][p][1] >= MIN_CELLS and PB[y][p][1] >= MIN_CELLS]
            if len(shared) >= MIN_PAT:
                D = np.array([lcpm(PB[x][p][0]) - lcpm(PB[y][p][0]) for p in shared])
                pv = stats.ttest_1samp(D, 0, axis=0).pvalue
                lfc = D.mean(0); cons = np.maximum((D > 0).mean(0), (D < 0).mean(0)); test = 'paired'
            else:
                X1 = np.array([lcpm(PB[x][p][0]) for p in npat(x)]); X2 = np.array([lcpm(PB[y][p][0]) for p in npat(y)])
                pv = stats.ttest_ind(X1, X2, axis=0, equal_var=False).pvalue
                lfc = X1.mean(0) - X2.mean(0)
                cons = np.where(lfc > 0, (X1.min(0) > np.median(X2, 0)) * 1.0, (X1.max(0) < np.median(X2, 0)) * 1.0); test = 'unpaired'
            pv = np.nan_to_num(pv, nan=1.0)
            q = multipletests(pv, method='fdr_bh')[1]
            n_de = int(((np.abs(lfc) > LFC) & (cons >= CONSIST) & (q < 0.05)).sum())
            ok = n_de >= MIN_DE
            log.append(dict(a=x, b=y, test=test, n_patients=len(shared), n_de=n_de, merged=not ok, centroid_r=round(r, 3)))
            if ok: distinct.add(frozenset((x, y))); continue
            keep, drop = (x, y) if size[x] >= size[y] else (y, x)
            do_merge(keep, drop); merged_any = True
            break
        if not merged_any: break
    # renumber by size
    order = {c: i for i, c in enumerate(sorted(size, key=lambda c: -size[c]))}
    print(f'   {comp}: {len(set(lab))} clusters at resolution {res} -> {len(size)} states after merging', flush=True)
    return np.array([f'{comp}_{order[c]}' for c in cl.values]), pd.DataFrame(log).assign(compartment=comp)


summary, labels, sigs = [], {}, {}
for comp, mask in COMP.items():
    a = A[mask].copy()
    print(f'== {comp}: {a.n_obs} cells', flush=True)
    a.obsm['X_c'] = embed(a)
    lab_m, st = merge_states(a, comp); res = 2.0
    a.obs['state'] = lab_m
    mk = markers(a, 'state')
    # recurrence
    rec = []
    for stt, d in a.obs.groupby('state'):
        rec.append(dict(state=stt, n_cells=len(d), n_patients_ge20=int((d.patient.value_counts() >= 20).sum()),
                        n_datasets_ge20=int((d.dataset.value_counts() >= 20).sum()),
                        top_dataset=d.dataset.value_counts(normalize=True).index[0],
                        top_dataset_share=round(d.dataset.value_counts(normalize=True).iloc[0], 2),
                        top_patient_share=round(d.patient.value_counts(normalize=True).iloc[0], 2),
                        median_dbl=round(d.dbl_score.median(), 3), median_contam=round(d.decontX_contamination.median(), 3),
                        median_umi=int(d.total_counts.median()), median_genes=int(d.n_genes.median()),
                        median_ribo=round(float(d.pct_ribo.median()), 2), median_stress=round(float(d.stress_score.median()), 3), markers=', '.join(mk.get(stt, [])[:12])))
    R = pd.DataFrame(rec).set_index('state')
    R['recurrent'] = (R.n_patients_ge20 >= 3) & (R.n_datasets_ge20 >= 2)
    # leave-one-dataset-out replication
    big = [d for d, n in a.obs.dataset.value_counts().items() if n >= 200]
    held = {}
    for dset in big:
        tr = a[a.obs.dataset != dset].copy(); mk_tr = markers(tr, 'state')
        te = a[a.obs.dataset == dset].copy()
        if te.obs['sample'].nunique() > 1: te.obsm['X_t'] = embed(te, n_hvg=1500, npc=20)
        else: te.obsm['X_t'] = embed(te, n_hvg=1500, npc=20)
        te.obs['hc'] = cluster(te, 'X_t', 1.0)
        for stt, genes in mk_tr.items():
            gg = [g for g in genes if g in te.var_names]
            if len(gg) < 5: continue
            sc.tl.score_genes(te, gg, score_name='sig', random_state=0)
            best = 0
            for hc, dd in te.obs.groupby('hc'):
                if len(dd) < 20 or len(dd) == te.n_obs: continue
                yy = te.obs.hc == hc
                best = max(best, roc_auc_score(yy, te.obs.sig))
            held[(stt, dset)] = best
    H = pd.Series(held).unstack() if held else pd.DataFrame()
    for stt in R.index:
        v = H.loc[stt] if stt in H.index else pd.Series(dtype=float)
        R.loc[stt, 'datasets_tested'] = int(v.notna().sum())
        R.loc[stt, 'datasets_replicated'] = int((v >= 0.8).sum())
        R.loc[stt, 'heldout_AUROC'] = '; '.join(f'{k}:{x:.2f}' for k, x in v.dropna().items())
    R['replicated'] = R.datasets_replicated >= np.minimum(2, R.datasets_tested)
    R['robust_state'] = R.recurrent & R.replicated & (R.datasets_tested >= 1)
    # robust but dominated by one dataset or one patient -> provisional (may be batch- or patient-driven)
    R['dominated'] = (R.top_dataset_share > 0.6) | (R.top_patient_share > 0.5)
    # low-quality states: low complexity, ambient-dominated or ribosome-dominated relative to the compartment
    g0, c0, r0 = a.obs.n_genes.median(), a.obs.decontX_contamination.median(), a.obs.pct_ribo.median()
    R['low_quality'] = (R.median_genes < 0.6 * g0) | ((R.median_contam > 0.15) & (R.median_contam > 2 * c0)) | ((R.median_ribo > 2 * r0) & (R.median_genes < 0.8 * g0))
    R['tier'] = np.where(R.low_quality, 'low-quality', np.where(R.robust_state & ~R.dominated, 'robust',
                         np.where(R.robust_state, 'provisional', 'not robust')))
    R.to_csv(f'{OUT}/table_states_{comp}.tsv', sep='\t'); st.to_csv(f'{OUT}/table_merge_log_{comp}.tsv', sep='\t', index=False)
    print(R.drop(columns='markers').to_string())
    for stt in R.index: sigs[stt] = mk.get(stt, [])
    labels[comp] = a.obs['state']
    if 'state_l1' in a.obs: labels[comp + '_l1'] = a.obs['state_l1'].rename('state')
    summary.append(dict(compartment=comp, cells=a.n_obs, resolution=res, n_states=len(R), n_recurrent=int(R.recurrent.sum()),
                        n_robust=int((R.tier == 'robust').sum()), n_provisional=int((R.tier == 'provisional').sum())))
    sc.pp.neighbors(a, use_rep='X_c', n_neighbors=15, random_state=0); sc.tl.umap(a, random_state=0)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    for ax, c in zip(axes, ['state', 'dataset', 'patient']):
        sc.pl.umap(a, color=c, ax=ax, show=False, legend_loc='on data' if c == 'state' else 'right margin', legend_fontsize=5, frameon=False, title=f'{comp}: {c}')
    fig.tight_layout(); fig.savefig(f'{OUT}/fig_umap_{comp}.png', dpi=130); plt.close(fig)
    if comp == 'Malignant':
        a.write_h5ad(f'{V2}/scrna_malignant_v2.h5ad', compression='gzip')
    del a

if ONLY: raise SystemExit('test mode: done')
lab = pd.concat([v for k, v in labels.items() if not k.endswith('_l1')]); lab.name = 'state_v2'
if 'TNK_l1' in labels: labels['TNK_l1'].rename('state_l1').to_frame().to_csv(f'{V2}/state_labels_TNK_l1.tsv.gz', sep='\t')
lab.to_frame().join(A.obs['stress_score']).to_csv(f'{V2}/state_labels_v2.tsv.gz', sep='\t')
json.dump(sigs, open(f'{OUT}/state_markers_v2.json', 'w'), indent=1)
pd.DataFrame(summary).to_csv(f'{OUT}/table_compartment_summary.tsv', sep='\t', index=False)
print(pd.DataFrame(summary).to_string(index=False))

# ---------------- malignant NMF meta-programmes (per sample, integration-free)
M = sc.read_h5ad(f'{V2}/scrna_malignant_v2.h5ad')
progs = []
for smp, d in M.obs.groupby('sample'):
    if len(d) < 100: continue
    x = M[d.index]
    if x.n_obs > 2000: x = x[rng.choice(x.n_obs, 2000, replace=False)]
    x = x.copy()
    try: sc.pp.highly_variable_genes(x, n_top_genes=2000, flavor='seurat_v3', layer='counts')
    except ValueError: sc.pp.highly_variable_genes(x, n_top_genes=2000, flavor='seurat')
    x = x[:, x.var.highly_variable & ~x.var_names.isin(A.var_names[BADG0])]
    X = x.X.toarray() if hasattr(x.X, 'toarray') else np.asarray(x.X)
    X = np.clip(X - X.mean(0), 0, None)       # relative expression, negatives to 0 (Gavish et al.)
    for k in range(4, 10):
        W = NMF(n_components=k, init='nndsvda', random_state=0, max_iter=400).fit(X).components_
        for j in range(k):
            progs.append(dict(sample=smp, dataset=d.dataset.iloc[0], patient=d.patient.iloc[0], k=k,
                              genes=list(x.var_names[np.argsort(W[j])[::-1][:50]])))
print('NMF programmes', len(progs))
G = [set(p['genes']) for p in progs]
n = len(G)
ov = np.zeros((n, n), dtype=np.int16)
for i in range(n):
    for j in range(i + 1, n):
        ov[i, j] = ov[j, i] = len(G[i] & G[j])
smp = np.array([p['sample'] for p in progs])
# robust programmes: recur within sample (>=35/50 with another k) and across samples (>=10/50 with another sample)
within = np.array([(ov[i][(smp == smp[i]) & (np.arange(n) != i)] >= 35).any() for i in range(n)])
across = np.array([(ov[i][smp != smp[i]] >= 10).any() for i in range(n)])
rob = np.where(within & across)[0]
# remove within-sample redundancy (keep the programme with most cross-sample overlap)
score = np.array([(ov[i][smp != smp[i]] >= 10).sum() for i in range(n)])
keep = []
for i in rob[np.argsort(-score[rob])]:
    if not any(smp[j] == smp[i] and ov[i, j] >= 10 for j in keep): keep.append(i)
print('robust non-redundant programmes', len(keep))
# greedy clustering into meta-programmes (Gavish et al.: seed = programme with most >=10 overlaps)
rem, MPs = list(keep), []
while rem:
    sub_ov = ov[np.ix_(rem, rem)]
    seed = rem[int(np.argmax((sub_ov >= 10).sum(1)))]
    members = [seed]; genes_mp = set(G[seed])
    cand = [i for i in rem if i != seed]
    while cand:
        best = max(cand, key=lambda i: len(G[i] & genes_mp))
        if len(G[best] & genes_mp) < 10: break
        members.append(best); cand.remove(best)
        cnt = pd.Series([g for m in members for g in G[m]]).value_counts()
        genes_mp = set(cnt.index[:50])
    if len(members) >= 3:
        cnt = pd.Series([g for m in members for g in G[m]]).value_counts()
        MPs.append(dict(n_programmes=len(members), n_samples=len({smp[m] for m in members}),
                        n_patients=len({progs[m]['patient'] for m in members}), n_datasets=len({progs[m]['dataset'] for m in members}),
                        datasets=', '.join(sorted({progs[m]['dataset'] for m in members})), genes=list(cnt.index[:50])))
    rem = [i for i in rem if i not in members]
MPdf = pd.DataFrame(MPs).sort_values('n_samples', ascending=False).reset_index(drop=True)
MPdf.index = [f'MP{i + 1}' for i in range(len(MPdf))]
MPdf.assign(top_genes=MPdf.genes.map(lambda g: ', '.join(g[:15]))).drop(columns='genes').to_csv(f'{OUT}/table_malignant_metaprogrammes.tsv', sep='\t')
json.dump({k: v for k, v in zip(MPdf.index, MPdf.genes)}, open(f'{OUT}/malignant_metaprogrammes.json', 'w'), indent=1)
print(MPdf.assign(top=MPdf.genes.map(lambda g: ', '.join(g[:12]))).drop(columns='genes').to_string())
