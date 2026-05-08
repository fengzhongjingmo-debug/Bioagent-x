#!/usr/bin/env python3
"""Create forced tool-use pilot queries for upstream A1 trajectory capture."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


QUERIES = [
    (
        "tool_omim_currarino_mnx1",
        "Use Python/pandas to inspect the OMIM data lake table columns first, then find records related to Currarino syndrome or Currarino triad. Return the most likely gene symbol and cite the matching table evidence. You must use <execute> before the final answer.",
    ),
    (
        "tool_omim_marfan_fbn1",
        "Use Python/pandas to inspect OMIM table columns first, then search for Marfan syndrome. Return the strongest associated gene symbol and the evidence row. You must use <execute> before the final answer.",
    ),
    (
        "tool_disgenet_marfan_genes",
        "Use Python/pandas to inspect the DisGeNET data lake table columns first, then search for Marfan Syndrome. Return the gene list and identify the canonical causal gene if present. You must use <execute> before the final answer.",
    ),
    (
        "tool_gene_info_fbn1_location",
        "Use Python/pandas to inspect gene_info.parquet columns first, then retrieve the entry for FBN1. Return chromosome/location/name fields that are available. You must use <execute> before the final answer.",
    ),
    (
        "tool_gene_info_mnx1_location",
        "Use Python/pandas to inspect gene_info.parquet columns first, then retrieve the entry for MNX1. Return chromosome/location/name fields that are available. You must use <execute> before the final answer.",
    ),
    (
        "tool_omim_brca1_phenotypes",
        "Use Python/pandas to inspect OMIM table columns first, then retrieve OMIM records for BRCA1. Summarize associated phenotypes and MIM identifiers. You must use <execute> before the final answer.",
    ),
    (
        "tool_disgenet_cystic_fibrosis",
        "Use Python/pandas to inspect DisGeNET columns first, then search for Cystic Fibrosis. Return the listed genes and identify the canonical causal gene. You must use <execute> before the final answer.",
    ),
    (
        "tool_omim_cystic_fibrosis_cftr",
        "Use Python/pandas to inspect OMIM columns first, then search for Cystic Fibrosis. Return the most relevant gene symbol and matching phenotype text. You must use <execute> before the final answer.",
    ),
    (
        "tool_gene_info_tp53",
        "Use Python/pandas to inspect gene_info.parquet columns first, then retrieve TP53. Return official symbol, gene name, chromosome or map location if available. You must use <execute> before the final answer.",
    ),
    (
        "tool_omim_tp53_li_fraumeni",
        "Use Python/pandas to inspect OMIM columns first, then search for Li-Fraumeni syndrome and TP53. Return the relevant gene and evidence. You must use <execute> before the final answer.",
    ),
    (
        "tool_disgenet_alzheimer_apoe",
        "Use Python/pandas to inspect DisGeNET columns first, then search for Alzheimer disease. Return genes listed in the relevant row(s), and state whether APOE appears. You must use <execute> before the final answer.",
    ),
    (
        "tool_gene_info_apoe",
        "Use Python/pandas to inspect gene_info.parquet columns first, then retrieve APOE. Return available gene name and location fields. You must use <execute> before the final answer.",
    ),
    (
        "tool_omim_huntington_htT",
        "Use Python/pandas to inspect OMIM columns first, then search for Huntington disease. Return the associated gene symbol and evidence. You must use <execute> before the final answer.",
    ),
    (
        "tool_gene_info_htT",
        "Use Python/pandas to inspect gene_info.parquet columns first, then retrieve HTT. Return official symbol, gene name, chromosome or map location if available. You must use <execute> before the final answer.",
    ),
    (
        "tool_disgenet_parkinson_lrrk2",
        "Use Python/pandas to inspect DisGeNET columns first, then search for Parkinson disease. Return listed genes and state whether LRRK2 appears. You must use <execute> before the final answer.",
    ),
    (
        "tool_omim_retinoblastoma_rb1",
        "Use Python/pandas to inspect OMIM columns first, then search for retinoblastoma. Return the associated gene symbol and evidence. You must use <execute> before the final answer.",
    ),
    (
        "tool_gene_info_rb1",
        "Use Python/pandas to inspect gene_info.parquet columns first, then retrieve RB1. Return official symbol, gene name, chromosome or map location if available. You must use <execute> before the final answer.",
    ),
    (
        "tool_disgenet_breast_cancer_brca",
        "Use Python/pandas to inspect DisGeNET columns first, then search for Breast Cancer. Return genes listed in the relevant row(s), and state whether BRCA1 and BRCA2 appear. You must use <execute> before the final answer.",
    ),
    (
        "tool_omim_duchenne_dmd",
        "Use Python/pandas to inspect OMIM columns first, then search for Duchenne muscular dystrophy. Return the associated gene symbol and evidence. You must use <execute> before the final answer.",
    ),
    (
        "tool_gene_info_dmd",
        "Use Python/pandas to inspect gene_info.parquet columns first, then retrieve DMD. Return official symbol, gene name, chromosome or map location if available. You must use <execute> before the final answer.",
    ),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        for task_id, query in QUERIES:
            f.write(json.dumps({"task_id": task_id, "query": query}, ensure_ascii=False) + "\n")
    print(f"Wrote {len(QUERIES)} queries to {args.output}")


if __name__ == "__main__":
    main()
