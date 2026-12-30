"""Repository root, resolved from this file's location.

Every script derives its input and output paths from ROOT, so the pipeline can be run from any
working directory.
"""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW = f'{ROOT}/data/raw'
PROCESSED = f'{ROOT}/data/processed'
RESULTS = f'{ROOT}/results'
