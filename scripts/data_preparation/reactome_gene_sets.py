"""Build reference gene sets from Reactome, exactly as the database defines them.

Fig. 2f previously carried a column called "Iodide metabolism" whose ten genes were written by hand
inside malignant_state_characterisation.py. They were never in gene_sets_used.json, so
gene_set_provenance did not see them. The axis is real and Reactome defines it, so the hand-written
list is replaced here by the pathway itself.

Source: Reactome pathway R-HSA-209968 "Thyroxine biosynthesis", Homo sapiens, database version 99,
fetched 2026-12-24 from the Reactome ContentService and cached under data/raw/reactome/. The gene
set is every distinct UniProt-backed gene name among the pathway's participating reference entities
- Reactome's own membership, with nothing added or removed.

Output: data/processed/gene_sets/reactome_sets.json (set + provenance)
        data/processed/gene_sets_used.json (updated in place; backup alongside)
"""
import os, json, hashlib, shutil, datetime

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
RAW = f'{ROOT}/data/raw/reactome'
OUTDIR = f'{ROOT}/data/processed/gene_sets'
USED = f'{ROOT}/data/processed/gene_sets_used.json'

STID = 'R-HSA-209968'
KEY = 'Thyroxine biosynthesis (Reactome)'


def sha256(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def main():
    ent_f = f'{RAW}/{STID}_referenceEntities.json'
    pw_f = f'{RAW}/{STID}_pathway.json'
    for f in (ent_f, pw_f, f'{RAW}/VERSION'):
        if not os.path.exists(f):
            raise SystemExit(f'missing {f}; re-fetch from the Reactome ContentService')
    version = open(f'{RAW}/VERSION').read().strip()
    pw = json.load(open(pw_f))
    ents = json.load(open(ent_f))

    if pw.get('displayName') != 'Thyroxine biosynthesis':
        raise SystemExit(f'unexpected pathway: {pw.get("displayName")!r}')
    species = [s.get('displayName') for s in pw.get('species', [])]
    if species != ['Homo sapiens']:
        raise SystemExit(f'unexpected species: {species}')

    genes = sorted({e['geneName'][0] for e in ents
                    if e.get('databaseName') == 'UniProt' and e.get('geneName')})
    if not 10 <= len(genes) <= 40:
        raise SystemExit(f'{len(genes)} genes is outside the sane range; check the fetch')
    print(f'{STID}  {pw["displayName"]}  Reactome v{version}')
    print(f'{len(genes)} genes: {", ".join(genes)}')

    os.makedirs(OUTDIR, exist_ok=True)
    rec = {KEY: dict(
        name=KEY, genes=genes, n_genes=len(genes),
        source=f'Reactome pathway {STID} "{pw["displayName"]}", Homo sapiens, database version {version}',
        stable_id=STID, reactome_version=version,
        url=f'https://reactome.org/content/detail/{STID}',
        citation=('Milacic M, et al. The Reactome Pathway Knowledgebase 2024. Nucleic Acids Res 52, '
                  'D672-D678 (2024). doi:10.1093/nar/gkad1025'),
        membership_rule=('every distinct UniProt-backed gene name among the pathway participants, as '
                         'returned by /data/participants/<id>/referenceEntities; nothing added or removed'),
        source_files={os.path.basename(f): sha256(f)[:32] for f in (ent_f, pw_f)},
        retrieved=datetime.date.today().isoformat(),
        built_by='scripts/data_preparation/reactome_gene_sets.py',
        replaces=dict(name='Iodide metabolism', n_genes=10,
                      genes=['TPO', 'IYD', 'SLC26A4', 'SLC5A5', 'DUOX1', 'DUOX2', 'DUOXA1',
                             'DUOXA2', 'TG', 'TSHR'],
                      note=('Hand-written inside malignant_state_characterisation.py, with no recorded '
                            'derivation and no entry in gene_sets_used.json. Withdrawn.')))}
    with open(f'{OUTDIR}/reactome_sets.json', 'w') as f:
        json.dump(rec, f, indent=1)

    used = json.load(open(USED))
    shutil.copy2(USED, USED + '.pre_reactome')
    used[KEY] = genes
    with open(USED, 'w') as f:
        json.dump(used, f, indent=1)
    print(f'\nwrote    data/processed/gene_sets/reactome_sets.json')
    print(f'updated  data/processed/gene_sets_used.json  (+{KEY!r}); backup .pre_reactome')


if __name__ == '__main__':
    main()
