# Reference Peptide Databases Directory (`data/dbs_raw/`)

Place manually downloaded `.fasta`, `.csv`, or `.tsv` peptide database files in this directory so Module 3 (`src/database_mod3.py`) automatically ingests, deduplicates, and indexes them into your local `data/peptide_vault.duckdb` analytical vault.

## Included Seed File
- `curated_amp_acp_reference.csv`: Minimal 53-entry curated benchmark reference subset compiled from canonical published AMP/ACP literature strictly for local testing, unit verification, and initial offline demonstration.

## Official Public Peptide Databases (Download Directly from Upstream Portals)
To respect upstream database terms of use and avoid bulk third-party redistribution, download full releases directly from their official portals and cite the original publications (see [`CITATIONS.md`](../../CITATIONS.md)):

1. **DBAASP v3** (Database of Antimicrobial Activity and Structure of Peptides)
   - Portal & REST API: https://dbaasp.org/
   - Can also be synchronized directly from Module 3 via its public REST API.
2. **DRAMP 3.0 / 4.0** (Data Repository of Antimicrobial Peptides)
   - Portal: http://dramp.cpu-bioinfor.org/
3. **APD3** (The Antimicrobial Peptide Database — academic/non-commercial terms)
   - Portal: https://aps.unmc.edu/
4. **CancerPPD 2.0** (Anticancer Peptide Database — academic/non-commercial terms)
   - Portal: https://webs.iiitd.edu.in/raghava/cancerppd2/
5. **CAMPr4** (Collection of Anti-Microbial Peptides)
   - Portal: https://camp.bicnirrh.res.in/
