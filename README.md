# SAP-FISH

SAP-FISH is an RNA in situ detection method. This repository provides processed
cell-level RNA data, frozen cell classifications and the final analysis methods.

## Data and dependencies

Install the analysis dependencies with:

    python -m pip install numpy pandas scipy matplotlib scikit-learn

environment.yml lists additional dependencies for the optional image methods.

- data/SSC: final 18-gene counts, coordinates and matching frozen annotations.
- data/ARC: four Chow animals, final 4 px count features, coverage, 23/21/14-gene
  analysis inputs, frozen five-program labels, pure 3V-lumen distances and LOSO.
- data/Fasted_Refed: the separate six-animal target-cell and animal-level data.
- method_performance/data: probe optimization, mismatch and benchmark source data.

A valid zero count differs from insufficient-coverage NA. Cell counts,
identities and frozen labels are retained without reselection or reclustering.

## Main entries

Run from the repository root:

    python analysis/SSC/analyze_ssc.py
    python analysis/ARC/analyze_arc.py

These read the matrices and attach the saved classifications/spatial metadata.
They do not recluster cells. Add --output-dir with a new directory to export
joined tables and the ARC 14-gene raw-count column view.

The following original LOSO entry was run with the supplied frozen inputs:

    python analysis/run.py --step validate_loso --config configs/arc_frozen_project.json --expression-matrices-root data/ARC/frozen/gene_expression_matrices --neuron-programs-root data/ARC/frozen/neuronal_programs --output-parent results/loso

Formal LOSO evaluates the 829 PRIMARY neurons. Exact and within1px feature
representations each provide a **centered cosine similarity** prediction
(equivalent to Pearson correlation across pairwise-observed genes) and a Spearman
rank-correlation prediction. The original four-vote conservative assignment and
tie handling are unchanged. Output fields named `cosine` represent centered
cosine similarity, not uncentered cosine similarity.
Within1px describes the RNA assignment feature and does not change the formal
4 px cell territory. The 1,502 EXTENDED neurons are retained for the separate
cross-animal biological analyses, not additional LOSO sensitivity validation.
The reproduced PRIMARY assignment coverage is about 80.5%, with about 81.6%
agreement among assigned cells; this is agreement with frozen labels, not
independent ground-truth accuracy. Saved PRIMARY LOSO outputs are in
data/ARC/frozen/loso_validation/. The separate cross-animal profile comparison below
uses conventional (uncentered) cosine similarity.

Animal-level feeding-state statistics:

    python analysis/run.py --step feeding_statistics --config configs/project.example.json --project-root results/feeding_workspace --output-dir results/feeding_statistics

The formal endpoint is mean log1p RNA density for Baiap2 and Vgf, with three
Fasted and three Refed animals, two-sided Welch tests and two-gene Holm correction.
The reproduced adjusted P values are 0.011821 and 0.035369. Target selection,
corrected sample identities and expression-state definitions are preserved.
Results are written to a new timestamped output folder. Feeding-state analyses
use the formal exact-count/log1p-density inputs. The retained
target-selection and gene-quantification calculators require explicitly supplied
prepared cell-master/label CSVs; the supplied frozen tables are the inputs for the
public animal-level Welch/Holm command above.

## Figure 3J count comparison

The formal descriptive comparison uses 18 SAP-FISH genes, 151 STARmap genes and
18 snRNA-seq genes. The included script calculates the final comparison
without figure-formatting code:

    python analysis/SSC/compare_detection_counts.py

The frozen SSC per-gene means and independent STARmap reanalysis table are in
`data/SSC/`. To recalculate the SSC means from the supplied cell-level SAP-FISH
and snRNA-seq raw-UMI matrices:

    python analysis/SSC/calculate_ssc_gene_means.py

The supplied `calculate_ssc_gene_means.py` implements this calculation. Zeros are included;
the comparison is descriptive and does not perform a cross-platform significance
test. Add `--output-dir` with a new directory to either command to save tables.
STARmap values are read from the supplied reanalysis, without recalculating it.

The formal S8 cross-animal cosine comparison can be run with:

    python analysis/run.py --step compare_animal_profiles --config configs/arc_frozen_project.json --output-parent results/animal_profiles

This retains the PRIMARY, exact-count, log1p-mean comparison against the
equal-weight expression centroid of the other three animals.

## Final parameters and optional methods

Final cell RNA counts use a **4 px** territory and the recorded coverage rules.
WT brain background detection uses SNR 7.0 and the DAPI reference support-mask
scale is 0.7. These are fixed formal settings.
configs/method_defaults.json contains the retained method parameters;
configs/samples contains representative accepted spot/landmark records.
The formal Chow analysis scope is 23 genes, with separate 21-gene cell-analysis
and 14-gene neuronal-identity sets in configs/gene_sets.json. The released
23-gene scope does not describe the full set of genes measured experimentally.
Baiap2 and Vgf are excluded from Chow analysis inputs; they remain in the
separate formal Fasted/Refed experiment.

image_processing contains the retained registration, Cellpose/manual curation,
4 px expansion, LoG detection and exact mask reassignment methods. Provide the
actual images, curated label masks and accepted per-gene thresholds for these
optional methods. Set `curate_nuclei.NUCLEUS_MASK` in the method configuration
to the accepted input mask. `expand_nuclei.NUCLEUS_MASK` similarly names
the accepted analysis mask for the fixed 4 px expansion.
These optional methods have not been validated end to end with raw images here.
BACKGROUND_SIGMA is an image-background scale, not a cell-territory radius.

Spatial analysis uses nuclear-centroid distance to the pure 3V lumen, in pixels.
The coordinate system and final frozen distances are preserved.
method_performance retains the experimental counting and statistical methods;
formal probe optimization is part of the research results. Official S2 Cux2/PEG
and EGFP source tables and computations are retained, as are the
Hsp90ab1/Ddb1/Txn1 dynamic-range data and the Gapdh benchmark.
S7 raw UMI distributions are calculated by analysis/ARC/umi_distribution.py.
The S7 per-gene comparison can be reproduced with:

    python analysis/ARC/compare_reference_counts.py

The S2 positive-cell PEG comparison can be reproduced with:

    python method_performance/cux2_peg.py

S9C animal-level target-versus-other-Slc17a6-positive effects are supplied in
data/Fasted_Refed/S9C_*_animal_effects.csv.

## Sources and license

The SSC snRNA-seq data were generated by the laboratory and have been submitted
to GEO under accession **GSE229263**. The GEO submission is currently **private**
and is planned for public release upon publication of the SAP-FISH paper.
`data/SSC/SSC_snseq_rawUMI_18gene_cells.csv` is included for the formal analysis.
Before making this repository public, confirm that releasing this table is
consistent with the laboratory's data-release decision and timing.
Raw microscopy images are not included in this repository.

Public ARC reference:
[GSE93374](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE93374).

The STARmap 151-gene table is an independent reanalysis of
[JOBS public STARmap data](https://github.com/Arhit-Chakrabarti/JOBS/tree/main/STARmap)
and [GSE60361](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE60361):
975 + 931 Light cells, original 160-gene panel, 151 exact gene-name matches.
It is an independent derived table, with a median of about 0.906.
Original study: [Wang et al., Science 2018](https://doi.org/10.1126/science.aat5691).

Software author: **Shujing Huang**. MIT license; see LICENSE and CITATION.cff.

The retained cortical-depth calculators require their matching prepared typed
cell tables and preserve the original coordinate normalization. Marker profiles
use frozen PRIMARY/exact animal-level gene profiles; pure-lumen spatial values
are supplied in pixels. No complete figure-rendering workflow is promised.
