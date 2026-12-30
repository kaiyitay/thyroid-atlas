"""Gene lists excluded from feature selection, clustering and marker tests.

The same three exclusions are applied wherever features are chosen or markers are called, so they
are defined once here.

EXCLUDED_PATTERN   mitochondrial, ribosomal protein, immunoglobulin V/D/J/C and HLA genes, whose
                   abundance tracks dissociation and library chemistry rather than cell identity
SEX                sex-chromosome and X-inactivation genes, so that states cannot form on the sex
                   of the donor
STRESS             immediate-early, heat-shock and other dissociation-response genes (van den Brink
                   et al. 2017, Nat Methods; O'Flanagan et al. 2019, Genome Biol). These are
                   excluded from features, from the state merge test and from markers, and scored
                   per cell instead, so a dissociation response cannot itself become a cell state.
"""
EXCLUDED_PATTERN = r'^(MT-|RP[SL]\d|IG[HKL][VDJC]|HLA-)'

SEX = {'XIST', 'TSIX', 'RPS4Y1', 'DDX3Y', 'USP9Y', 'EIF1AY', 'KDM5D', 'UTY', 'ZFY', 'NLGN4Y',
       'TXLNGY', 'PRKY'}

STRESS = {'FOS', 'FOSB', 'FOSL1', 'FOSL2', 'JUN', 'JUNB', 'JUND', 'EGR1', 'EGR2', 'EGR3', 'ATF3', 'ATF4', 'IER2', 'IER3',
          'IER5', 'NR4A1', 'NR4A2', 'NR4A3', 'DUSP1', 'DUSP6', 'DUSP8', 'ZFP36', 'ZFP36L1', 'ZFP36L2', 'KLF2', 'KLF4',
          'KLF6', 'HSPA1A', 'HSPA1B', 'HSPA6', 'HSPA8', 'HSPB1', 'HSPD1', 'HSPE1', 'HSPH1', 'HSP90AA1', 'HSP90AB1',
          'DNAJA1', 'DNAJB1', 'DNAJB4', 'BAG3', 'CDKN1A', 'PPP1R15A', 'GADD45B', 'GADD45G', 'SOCS3', 'MCL1', 'BTG1',
          'BTG2', 'CCNL1', 'RHOB', 'CCN1', 'CCN2', 'CYR61', 'CTGF', 'SERTAD1', 'SRF', 'MYC', 'TNFAIP3', 'NFKBIA',
          'NFKBIZ', 'HBEGF', 'CXCL1', 'CXCL2', 'CXCL3', 'IRF1', 'UBC', 'H3F3B', 'H3-3B', 'SGK1', 'PLK2', 'TRIB1',
          'MAFF', 'ARC', 'CEBPB', 'CEBPD', 'KDM6B', 'PPP1R10', 'RGS2', 'SIK1', 'TIPARP', 'ERRFI1', 'NFIL3', 'KLF10'}
