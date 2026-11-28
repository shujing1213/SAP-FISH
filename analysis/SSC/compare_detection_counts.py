"""Formal Figure 3J descriptive calculations, from Fig3J_RNA_detection_comparison.py.
Uses frozen SSC18 means and the independent STARmap151 reanalysis. No significance test.
"""
import argparse
import csv
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
SAP_COLUMN = 'fish_mean_spots_per_cell'
SN_COLUMN = 'snseq_mean_UMIs_per_cell'
STAR_COLUMN = 'STARmap_light_pooled_mean_RNA_per_cell_n1906'
METHODS = ('SAP-FISH', 'STARmap', 'snRNA-seq')

def load_gene_counts(
    path,
    required_columns,
    expected_rows,
):

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:

        reader = csv.DictReader(file)

        required = set(
            ("gene",) + required_columns
        )

        missing = sorted(
            required - set(reader.fieldnames or [])
        )

        if missing:

            raise ValueError(
                f"{path.name} 缺少列：{missing}"
            )

        rows = list(reader)

    if len(rows) != expected_rows:

        raise ValueError(
            f"{path.name} 应有{expected_rows}行，"
            f"实际{len(rows)}行。"
        )

    genes = [
        row["gene"].strip()
        for row in rows
    ]

    if (
        any(not gene for gene in genes)
        or len(set(genes)) != len(genes)
    ):

        raise ValueError(
            f"{path.name} 存在空或重复基因名。"
        )

    numeric = {}

    for column in required_columns:

        try:

            array = np.array(
                [
                    float(row[column])
                    for row in rows
                ],
                dtype=float,
            )

        except (ValueError, TypeError) as exc:

            raise ValueError(
                f"{path.name} 的{column}存在非数值。"
            ) from exc

        if (
            not np.all(np.isfinite(array))
            or np.any(array < 0)
        ):

            raise ValueError(
                f"{path.name} 的{column}"
                "存在非有限值或负计数。"
            )

        numeric[column] = array

    return genes, numeric

def write_csv(path, header, rows):

    with path.open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as file:

        writer = csv.writer(file)

        writer.writerow(header)
        writer.writerows(rows)

def fmt(value):

    return f"{value:.6f}"

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ssc-csv', type=Path, default=ROOT / 'data/SSC/SSC_18gene_mean_counts_STARmap_style.csv')
    parser.add_argument('--starmap-csv', type=Path, default=ROOT / 'data/SSC/STARmap_151genes_VIS160_light_vs_Zeisel_GSE60361_reanalysis.csv')
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    ssc_genes, ssc = load_gene_counts(args.ssc_csv, (SAP_COLUMN, SN_COLUMN), expected_rows=18)
    star_genes, star = load_gene_counts(args.starmap_csv, (STAR_COLUMN,), expected_rows=151)
    values = [ssc[SAP_COLUMN], star[STAR_COLUMN], ssc[SN_COLUMN]]
    assert [len(array) for array in values] == [18, 151, 18]
    sources = (
        "SSC SAP-FISH",
        "STARmap VIS160 two Light replicates",
        "SSC snRNA-seq",
    )

    n_cells = (
        3459,
        1906,
        13927,
    )

    gene_lists = (
        ssc_genes,
        star_genes,
        ssc_genes,
    )

    summary = []
    long_rows = []

    for method, source, ncell, genes, array in zip(
        METHODS,
        sources,
        n_cells,
        gene_lists,
        values,
    ):

        q5, q25, median, q75, q95 = np.percentile(
            array,
            [5, 25, 50, 75, 95],
        )

        summary.append([
            method,
            source,
            len(array),
            ncell,
            fmt(float(array.mean())),
            fmt(float(median)),
            fmt(float(q5)),
            fmt(float(q25)),
            fmt(float(q75)),
            fmt(float(q95)),
            fmt(float(array.min())),
            fmt(float(array.max())),
        ])

        for gene, value in zip(
            genes,
            array,
        ):

            long_rows.append([
                method,
                source,
                gene,
                fmt(float(value)),
            ])

        print(
            f"{method:10s} "
            f"n_genes={len(array):3d}; "
            f"median={median:.4f}; "
            f"mean={array.mean():.4f}"
        )

    # --------------------------------------------------------
    # Save tables
    # --------------------------------------------------------

    if args.output_dir:
        table_dir = args.output_dir
        table_dir.mkdir(parents=True, exist_ok=False)
        write_csv(
            table_dir
            / "Fig3J_three_methods_gene_mean_counts.csv",
    
            [
                "method",
                "source",
                "gene",
                "mean_RNA_counts_per_cell",
            ],
    
            long_rows,
        )
    
        write_csv(
            table_dir
            / "Fig3J_three_methods_summary.csv",
    
            [
                "method",
                "source",
                "n_genes",
                "n_cells",
                "mean",
                "median",
                "p05",
                "p25",
                "p75",
                "p95",
                "minimum",
                "maximum",
            ],
    
            summary,
        )
    

if __name__ == '__main__':
    main()
