#!/bin/bash
# Download E-MTAB-16876 thyroid FNA CEL files (HTA 2.0); re-fetch incomplete files (<60 MB)
cd "$(dirname "$0")/../../data/raw/E-MTAB-16876"
for f in $(tail -n +2 E-MTAB-16876.sdrf.txt | awk -F'\t' '{for(i=1;i<=NF;i++) if($i ~ /\.CEL$/) print $i}'); do
  for t in 1 2 3; do
    s=$( [ -f cel/$f ] && stat -f%z cel/$f || echo 0 )
    [ "$s" -gt 60000000 ] && break
    curl -sL --retry 3 -C - -o cel/$f "https://ftp.ebi.ac.uk/biostudies/fire/E-MTAB-/876/E-MTAB-16876/Files/$f"
  done
done; echo done; ls -la cel | awk '$5>60000000' | wc -l
