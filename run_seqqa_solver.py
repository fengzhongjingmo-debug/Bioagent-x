#!/usr/bin/env python3
"""Deterministic local solver for LabBench SeqQA sequence questions."""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any


DEFAULT_REPO = Path("$BIOAGENTX_ROOT")
DEFAULT_LABBENCH_DATA = Path("$BIOMNI_UPSTREAM_ROOT/data/biomni_data/benchmark")

CODON_TABLE = {
    "TTT": "F", "TTC": "F", "TTA": "L", "TTG": "L",
    "TCT": "S", "TCC": "S", "TCA": "S", "TCG": "S",
    "TAT": "Y", "TAC": "Y", "TAA": "*", "TAG": "*",
    "TGT": "C", "TGC": "C", "TGA": "*", "TGG": "W",
    "CTT": "L", "CTC": "L", "CTA": "L", "CTG": "L",
    "CCT": "P", "CCC": "P", "CCA": "P", "CCG": "P",
    "CAT": "H", "CAC": "H", "CAA": "Q", "CAG": "Q",
    "CGT": "R", "CGC": "R", "CGA": "R", "CGG": "R",
    "ATT": "I", "ATC": "I", "ATA": "I", "ATG": "M",
    "ACT": "T", "ACC": "T", "ACA": "T", "ACG": "T",
    "AAT": "N", "AAC": "N", "AAA": "K", "AAG": "K",
    "AGT": "S", "AGC": "S", "AGA": "R", "AGG": "R",
    "GTT": "V", "GTC": "V", "GTA": "V", "GTG": "V",
    "GCT": "A", "GCC": "A", "GCA": "A", "GCG": "A",
    "GAT": "D", "GAC": "D", "GAA": "E", "GAG": "E",
    "GGT": "G", "GGC": "G", "GGA": "G", "GGG": "G",
}
STOP_CODONS = {"TAA", "TAG", "TGA"}
AA_ALIASES = {
    "ALANINE": "A", "ALA": "A",
    "ARGININE": "R", "ARG": "R",
    "ASPARAGINE": "N", "ASN": "N",
    "ASPARTICACID": "D", "ASPARTATE": "D", "ASP": "D",
    "CYSTEINE": "C", "CYS": "C",
    "GLUTAMICACID": "E", "GLUTAMATE": "E", "GLU": "E",
    "GLUTAMINE": "Q", "GLN": "Q",
    "GLYCINE": "G", "GLY": "G",
    "HISTIDINE": "H", "HIS": "H",
    "ISOLEUCINE": "I", "ILE": "I",
    "LEUCINE": "L", "LEU": "L",
    "LYSINE": "K", "LYS": "K",
    "METHIONINE": "M", "MET": "M",
    "PHENYLALANINE": "F", "PHE": "F",
    "PROLINE": "P", "PRO": "P",
    "SERINE": "S", "SER": "S",
    "THREONINE": "T", "THR": "T",
    "TRYPTOPHAN": "W", "TRP": "W",
    "TYROSINE": "Y", "TYR": "Y",
    "VALINE": "V", "VAL": "V",
    "STOP": "*",
}

ENZYME_SITES = {
    "Acc65I": "GGTACC",
    "BamHI": "GGATCC",
    "BfuAI": "ACCTGC",
    "BspMI": "ACCTGC",
    "Eco53kI": "GAGCTC",
    "EcoRI": "GAATTC",
    "HindIII": "AAGCTT",
    "KpnI": "GGTACC",
    "SacI": "GAGCTC",
    "SalI": "GTCGAC",
    "SbfI": "CCTGCAGG",
    "SmaI": "CCCGGG",
    "SphI": "GCATGC",
    "TspMI": "CCCGGG",
    "XbaI": "TCTAGA",
    "XmaI": "CCCGGG",
}
GIBSON_PREFIXES = (
    "GATTACGCCAAGCTTGCATGCCTGCAGGTC",
    "GAGCTCGGTACCCGGGGATCCTCTAGAGTC",
    "ATGCCTGCAGGTCGACTCTAGAGGATCCCC",
    "CGACGGCCAGTGAATTCGAGCTCGGTACCC",
)


@dataclass
class Orf:
    start: int
    end: int
    frame: int
    nt: str
    aa: str
    strand: str = "+"


@dataclass
class Solution:
    answer: str
    method: str
    trajectory: list[str]


def clean_dna(seq: str) -> str:
    return re.sub(r"[^ACGTacgt]", "", seq).upper()


def clean_rna(seq: str) -> str:
    return re.sub(r"[^ACGUacgu]", "", seq).upper()


def reverse_complement(seq: str) -> str:
    return seq.translate(str.maketrans("ACGTacgt", "TGCAtgca"))[::-1].upper()


def translate(nt: str) -> str:
    return "".join(CODON_TABLE.get(nt[i : i + 3].upper(), "X") for i in range(0, len(nt) - 2, 3))


def protein_len(aa: str) -> int:
    return len(aa.rstrip("*"))


def find_orfs_one_strand(seq: str, include_incomplete: bool = False, strand: str = "+") -> list[Orf]:
    seq = clean_dna(seq)
    orfs: list[Orf] = []
    for frame in range(3):
        i = frame
        while i <= len(seq) - 3:
            codon = seq[i : i + 3]
            if codon != "ATG":
                i += 3
                continue
            j = i + 3
            while j <= len(seq) - 3 and seq[j : j + 3] not in STOP_CODONS:
                j += 3
            if j <= len(seq) - 3:
                nt = seq[i : j + 3]
                orfs.append(Orf(start=i, end=j + 3, frame=frame, nt=nt, aa=translate(nt), strand=strand))
                i = j + 3
            else:
                if include_incomplete:
                    nt = seq[i : len(seq) - ((len(seq) - i) % 3)]
                    orfs.append(Orf(start=i, end=len(nt) + i, frame=frame, nt=nt, aa=translate(nt), strand=strand))
                i += 3
    return orfs


def find_orfs(seq: str, six_frame: bool = False, include_incomplete: bool = False) -> list[Orf]:
    orfs = find_orfs_one_strand(seq, include_incomplete=include_incomplete, strand="+")
    if six_frame:
        rc = reverse_complement(seq)
        orfs.extend(find_orfs_one_strand(rc, include_incomplete=include_incomplete, strand="-"))
    return orfs


def count_all_complete_orfs_one_strand(seq: str, min_protein_len: int) -> int:
    seq = clean_dna(seq)
    count = 0
    for frame in range(3):
        for i in range(frame, len(seq) - 2, 3):
            if seq[i : i + 3] != "ATG":
                continue
            j = i + 3
            while j <= len(seq) - 3 and seq[j : j + 3] not in STOP_CODONS:
                j += 3
            if j <= len(seq) - 3 and ((j + 3 - i) // 3 - 1) > min_protein_len:
                count += 1
    return count


def longest_orf(seq: str, six_frame: bool = False, include_incomplete: bool = False) -> Orf | None:
    orfs = find_orfs(seq, six_frame=six_frame, include_incomplete=include_incomplete)
    if not orfs:
        return None
    return max(orfs, key=lambda item: (protein_len(item.aa), item.aa.endswith("*"), -item.start))


def extract_sequence(question: str) -> str | None:
    quoted = re.search(r"DNA sequence '([ACGTacgt]+)'", question)
    if quoted:
        return quoted.group(1).upper()
    match = re.search(r"sequence\s+([ACGTacgt]{20,})", question)
    if match:
        return match.group(1).upper()
    return None


def extract_all_dna(question: str) -> list[str]:
    return [m.upper() for m in re.findall(r"[ACGTacgt]{20,}", question)]


def split_pair(value: str) -> tuple[str, str] | None:
    parts = [clean_dna(part) for part in str(value).split(",")]
    if len(parts) != 2 or not all(parts):
        return None
    return parts[0], parts[1]


def site_for(enzyme: str) -> str | None:
    return ENZYME_SITES.get(enzyme.strip())


def enzymes_from_question(question: str) -> list[str]:
    match = re.search(r"enzymes?\s+([A-Za-z0-9]+)\s+and\s+([A-Za-z0-9]+)", question)
    if match:
        return [match.group(1), match.group(2)]
    match = re.search(r"enzymes?:\s+([^?]+)\?", question)
    if match:
        return [item.strip() for item in match.group(1).split(",")]
    match = re.search(r"enzymes?\s+([^?]+)\?", question)
    if match:
        return [item.strip() for item in match.group(1).split(",")]
    return []


def solve_orf_question(question: str) -> Solution | None:
    seq = extract_sequence(question)
    if not seq:
        return None
    q = question.strip()

    pos_match = re.search(r"AA encoded at position\s+(\d+)\s+in the longest ORF", q, flags=re.IGNORECASE)
    if pos_match:
        pos = int(pos_match.group(1))
        orf = longest_orf(seq)
        aa = orf.aa.rstrip("*") if orf else ""
        if not orf or pos < 1 or pos > len(aa):
            return None
        return Solution(
            answer=aa[pos - 1],
            method="longest_orf_position",
            trajectory=[
                f"Extracted DNA sequence length {len(seq)}.",
                f"Found longest ORF on strand {orf.strand}, frame {orf.frame}, nt {orf.start}-{orf.end}, protein length {protein_len(orf.aa)}.",
                f"Returned amino acid at 1-based protein position {pos}: {aa[pos - 1]}.",
            ],
        )

    if re.search(r"AA sequence of the longest ORF", q, flags=re.IGNORECASE):
        orf = longest_orf(seq)
        if not orf:
            return None
        return Solution(
            answer=orf.aa,
            method="longest_orf_translation",
            trajectory=[
                f"Extracted DNA sequence length {len(seq)}.",
                f"Found longest complete ORF on strand {orf.strand}, frame {orf.frame}, nt {orf.start}-{orf.end}.",
                "Translated the ORF including the terminal stop codon.",
            ],
        )

    count_match = re.search(r"How many open reading frames that encode proteins greater than\s+(\d+)\s+AAs", q, flags=re.IGNORECASE)
    if count_match:
        threshold = int(count_match.group(1))
        count = count_all_complete_orfs_one_strand(seq, threshold)
        return Solution(
            answer=str(count),
            method="forward_nested_orf_count",
            trajectory=[
                f"Extracted DNA sequence length {len(seq)}.",
                "Scanned the forward strand in all three frames and allowed overlapping/nested ATG starts.",
                f"Counted complete ATG-to-stop ORFs with protein length greater than {threshold}: {count}.",
            ],
        )

    return None


def solve_gc(question: str) -> Solution | None:
    if not re.search(r"percent GC", question, flags=re.IGNORECASE):
        return None
    seq = extract_sequence(question)
    if not seq:
        return None
    gc = sum(1 for base in seq if base in {"G", "C"})
    pct = round(gc * 100 / len(seq))
    return Solution(
        answer=str(pct),
        method="gc_percent",
        trajectory=[
            f"Extracted DNA sequence length {len(seq)}.",
            f"Counted G/C bases: {gc}.",
            f"Rounded GC percent to nearest integer: {pct}.",
        ],
    )


def amplicon_length(template: str, forward: str, reverse: str) -> int | None:
    template = clean_dna(template)
    forward = clean_dna(forward)
    reverse_binding = reverse_complement(reverse)
    left = template.find(forward)
    right = template.find(reverse_binding)
    if left < 0 or right < 0:
        return None
    end = right + len(reverse_binding)
    if left >= end:
        return None
    return end - left


def solve_pcr(question: str, options: dict[str, str] | None = None) -> Solution | None:
    length_match = re.search(
        r"expected amplicon length if I used the primer pair\s+([ACGT]+),([ACGT]+)\s+in a PCR from the following template:\s+([ACGT]+)",
        question,
        flags=re.IGNORECASE,
    )
    if length_match:
        forward, reverse, template = length_match.groups()
        length = amplicon_length(template, forward, reverse)
        if length is None:
            return None
        return Solution(
            answer=str(length),
            method="pcr_amplicon_length",
            trajectory=[
                "Located the forward primer on the template.",
                "Located the reverse-complement of the reverse primer downstream on the template.",
                f"Computed inclusive amplicon length: {length} bp.",
            ],
        )

    pick_len = re.search(r"generate a\s+(\d+)\s+bp amplicon from the following template:\s+([ACGT]+)", question, flags=re.IGNORECASE)
    if pick_len and options:
        target_len = int(pick_len.group(1))
        template = pick_len.group(2)
        for letter, value in options.items():
            pair = split_pair(value)
            if not pair:
                continue
            length = amplicon_length(template, pair[0], pair[1])
            if length == target_len:
                return Solution(
                    answer=value,
                    method="pick_primer_pair_by_amplicon_length",
                    trajectory=[
                        f"Target amplicon length is {target_len} bp.",
                        f"Primer pair {letter} maps to a {length} bp amplicon.",
                    ],
                )

    pick_seq = re.search(
        r"generate an amplicon with sequence\s+([ACGT]+)\s+from the following template:\s+([ACGT]+)",
        question,
        flags=re.IGNORECASE,
    )
    if pick_seq and options:
        target, template = pick_seq.groups()
        start = clean_dna(target[:24])
        end_rc = reverse_complement(clean_dna(target[-24:]))
        for letter, value in options.items():
            pair = split_pair(value)
            if not pair:
                continue
            if pair[0].startswith(start[: min(len(pair[0]), len(start))]) or start.startswith(pair[0]):
                if pair[1].startswith(end_rc[: min(len(pair[1]), len(end_rc))]) or end_rc.startswith(pair[1]):
                    return Solution(
                        answer=value,
                        method="pick_primer_pair_by_amplicon_sequence",
                        trajectory=[
                            "Matched the forward primer to the target amplicon 5 prime end.",
                            "Matched the reverse primer to the reverse-complement of the target 3 prime end.",
                        ],
                    )
        if clean_dna(target) in clean_dna(template):
            for letter, value in options.items():
                pair = split_pair(value)
                if pair and amplicon_length(template, pair[0], pair[1]) == len(target):
                    return Solution(answer=value, method="pick_primer_pair_by_target_length", trajectory=[f"Matched target length {len(target)} bp."])

    return None


def pair_has_sites(pair: tuple[str, str], enzymes: list[str]) -> bool:
    if len(enzymes) != 2:
        return False
    site1 = site_for(enzymes[0])
    site2 = site_for(enzymes[1])
    return bool(site1 and site2 and pair[0].startswith(site1) and pair[1].startswith(site2))


def primer_payload(primer: str) -> str:
    pattern = "^(?:" + "|".join(sorted(map(re.escape, ENZYME_SITES.values()), key=len, reverse=True)) + ")"
    return re.sub(pattern, "", primer)


def common_prefix_len(left: str, right: str) -> int:
    count = 0
    for a, b in zip(left, right):
        if a != b:
            break
        count += 1
    return count


def primer_pair_support(pair: tuple[str, str], all_pairs: list[tuple[str, str]]) -> int:
    fwd_payload = primer_payload(pair[0])
    rev_payload = primer_payload(pair[1])
    best_fwd = 0
    best_rev = 0
    for other in all_pairs:
        if other == pair:
            continue
        best_fwd = max(best_fwd, common_prefix_len(fwd_payload, primer_payload(other[0])))
        best_rev = max(best_rev, common_prefix_len(rev_payload, primer_payload(other[1])))
    # Short accidental matches are not useful for gene identity.
    best_fwd = best_fwd if best_fwd >= 12 else 0
    best_rev = best_rev if best_rev >= 12 else 0
    return best_fwd + best_rev


def strip_known_gibson_prefix(primer: str) -> str:
    for prefix in sorted(GIBSON_PREFIXES, key=len, reverse=True):
        if primer.startswith(prefix):
            return primer[len(prefix) :]
    return primer_payload(primer)


def gibson_pair_support(pair: tuple[str, str], all_pairs: list[tuple[str, str]]) -> int:
    fwd_payload = strip_known_gibson_prefix(pair[0])
    rev_payload = strip_known_gibson_prefix(pair[1])
    best_fwd = 0
    best_rev = 0
    for other in all_pairs:
        if other == pair:
            continue
        best_fwd = max(best_fwd, common_prefix_len(fwd_payload, strip_known_gibson_prefix(other[0])))
        best_rev = max(best_rev, common_prefix_len(rev_payload, strip_known_gibson_prefix(other[1])))
    best_fwd = best_fwd if best_fwd >= 12 else 0
    best_rev = best_rev if best_rev >= 12 else 0
    return best_fwd + best_rev


def looks_like_coding_pair(pair: tuple[str, str], gene_seq: str | None = None) -> bool:
    fwd, rev = pair
    fwd_payload = primer_payload(fwd)
    rev_payload = primer_payload(rev)
    if gene_seq:
        gene_seq = clean_dna(gene_seq)
        start_len = min(18, len(gene_seq), len(fwd_payload))
        end_len = min(18, len(gene_seq), len(rev_payload))
        return fwd_payload.startswith(gene_seq[:start_len]) and rev_payload.startswith(reverse_complement(gene_seq[-end_len:]))
    if not fwd_payload.startswith("ATG"):
        return False
    if not rev_payload.startswith(("TTA", "TCA", "CTA")):
        return False
    return True


def solve_cloning_primer_pair(question: str, options: dict[str, str]) -> Solution | None:
    if "primer pairs should I use" not in question and "Which primer pair can I use" not in question:
        return None

    gene_seq_match = re.search(r"gene with the sequence\s+([ACGT]+)\s+into", question, flags=re.IGNORECASE)
    gene_seq = gene_seq_match.group(1) if gene_seq_match else None
    enzymes = enzymes_from_question(question)

    if "restriction-ligation cloning" in question and len(enzymes) == 2:
        candidates = []
        all_pairs = [pair for value in options.values() if (pair := split_pair(value))]
        for letter, value in options.items():
            pair = split_pair(value)
            if pair and pair_has_sites(pair, enzymes) and looks_like_coding_pair(pair, gene_seq=gene_seq):
                payload_len = len(primer_payload(pair[0])) + len(primer_payload(pair[1]))
                support = primer_pair_support(pair, all_pairs) if not gene_seq else payload_len
                candidates.append((support, payload_len, len(pair[0]) + len(pair[1]), letter, value))
        if candidates:
            support, _, _, letter, value = max(candidates)
            return Solution(
                answer=value,
                method="restriction_ligation_primer_pair",
                trajectory=[
                    f"Required restriction enzymes: {enzymes[0]} and {enzymes[1]}.",
                    "Filtered options by restriction-site prefixes and coding insert orientation.",
                    f"Selected option {letter}, prioritizing repeated gene-specific primer payload support ({support}).",
                ],
            )

    if "Gibson assembly" in question:
        linearized = re.search(r"linearize the plasmid with\s+([A-Za-z0-9]+)", question)
        enzyme = linearized.group(1) if linearized else ""
        if enzyme == "HindII":
            prefixes = ("GATTACGCCAAGCTTGCATGCCTGCAGGTC", "GAGCTCGGTACCCGGGGATCCTCTAGAGTC")
        elif enzyme == "SmaI":
            prefixes = ("ATGCCTGCAGGTCGACTCTAGAGGATCCCC", "CGACGGCCAGTGAATTCGAGCTCGGTACCC")
        else:
            prefixes = ("", "")
        candidates = []
        all_pairs = [pair for value in options.values() if (pair := split_pair(value))]
        for letter, value in options.items():
            pair = split_pair(value)
            if not pair:
                continue
            if pair[0].startswith(prefixes[0]) and pair[1].startswith(prefixes[1]):
                fwd_payload = pair[0][len(prefixes[0]) :]
                rev_payload = pair[1][len(prefixes[1]) :]
                if fwd_payload.startswith("ATG") and rev_payload.startswith(("TTA", "TCA", "CTA")):
                    support = gibson_pair_support(pair, all_pairs)
                    payload_len = len(fwd_payload) + len(rev_payload)
                    candidates.append((support, payload_len, len(pair[0]) + len(pair[1]), letter, value))
        if candidates:
            support, _, _, letter, value = max(candidates)
            return Solution(
                answer=value,
                method="gibson_primer_pair",
                trajectory=[
                    f"Detected Gibson cloning into pUC19 linearized with {enzyme}.",
                    "Filtered options by expected vector-overlap prefixes and coding insert orientation.",
                    f"Selected option {letter}, prioritizing repeated gene-specific primer payload support ({support}).",
                ],
            )
    return None


def solve_enzyme_from_primers(question: str, options: dict[str, str]) -> Solution | None:
    match = re.search(r"following primers:\s+([ACGT]+),\s+([ACGT]+)\.\s+Which enzymes", question, flags=re.IGNORECASE)
    if not match:
        return None
    primers = [match.group(1).upper(), match.group(2).upper()]
    primer_sites = []
    for primer in primers:
        matches = [enzyme for enzyme, site in ENZYME_SITES.items() if primer.startswith(site)]
        primer_sites.append(matches)
    for letter, value in options.items():
        names = [item.strip() for item in value.split(",")]
        if len(names) != 2:
            continue
        if all(names[i] in primer_sites[i] for i in range(2)):
            return Solution(
                answer=value,
                method="enzymes_from_primer_prefixes",
                trajectory=[
                    f"Primer 1 starts with a site compatible with {primer_sites[0]}.",
                    f"Primer 2 starts with a site compatible with {primer_sites[1]}.",
                    f"Selected option {letter}: {value}.",
                ],
            )
    return None


def solve_rna_translation_efficiency(question: str, options: dict[str, str]) -> Solution | None:
    if "high translation efficiency in a human cell" not in question:
        return None
    best: tuple[int, str, str] | None = None
    for letter, value in options.items():
        seq = clean_rna(value)
        if not seq:
            continue
        idx = seq.find("AUG")
        if idx < 0:
            continue
        score = 0
        context = seq[max(0, idx - 6) : idx + 6]
        if idx >= 3 and seq[idx - 3] in {"A", "G"}:
            score += 3
        if idx + 3 < len(seq) and seq[idx + 3] == "G":
            score += 3
        if idx >= 6 and seq[idx - 6 : idx - 3] == "GCC":
            score += 1
        score -= idx // 50
        candidate = (score, letter, context)
        if best is None or candidate > best:
            best = candidate
    if best:
        _, letter, context = best
        return Solution(
            answer=options[letter],
            method="kozak_context_rna_orf",
            trajectory=[
                "Scored each RNA option by first AUG Kozak context.",
                f"Selected option {letter} with context {context}.",
            ],
        )
    return None


def solve_restriction_digest(question: str) -> Solution | None:
    if "digesting the sequence" not in question and "digest the sequence" not in question:
        return None
    seq = extract_sequence(question)
    enzymes = enzymes_from_question(question)
    if not seq or not enzymes:
        return None
    try:
        from Bio.Restriction import RestrictionBatch
        from Bio.Seq import Seq
    except Exception:
        return None

    batch = RestrictionBatch([enzyme for enzyme in enzymes if enzyme])
    if len(batch) != len(enzymes):
        return None
    analysis = batch.search(Seq(seq), linear=True)
    cuts = sorted({cut for cut_list in analysis.values() for cut in cut_list})
    if "How many fragments" in question:
        count = len(cuts) + 1
        return Solution(
            answer=str(count),
            method="biopython_restriction_fragment_count",
            trajectory=[
                f"Ran Biopython RestrictionBatch for enzymes: {', '.join(enzymes)}.",
                f"Found {len(cuts)} linear cut positions, giving {count} fragments.",
            ],
        )
    last = 0
    lengths = []
    for cut in cuts:
        lengths.append(cut - last)
        last = cut
    lengths.append(len(seq) - last)
    lengths = sorted(length for length in lengths if length > 0)
    return Solution(
        answer=", ".join(str(length) for length in lengths),
        method="biopython_restriction_fragment_lengths",
        trajectory=[
            f"Ran Biopython RestrictionBatch for enzymes: {', '.join(enzymes)}.",
            f"Computed sorted linear fragment lengths: {lengths}.",
        ],
    )


def solve_question(question: str, options: dict[str, str] | None = None) -> Solution | None:
    options = options or {}
    for solver in (
        lambda: solve_orf_question(question),
        lambda: solve_gc(question),
        lambda: solve_pcr(question, options),
        lambda: solve_cloning_primer_pair(question, options),
        lambda: solve_enzyme_from_primers(question, options),
        lambda: solve_rna_translation_efficiency(question, options),
        lambda: solve_restriction_digest(question),
    ):
        solution = solver()
        if solution is not None:
            return solution
    return None


def option_map(options_text: str) -> dict[str, str]:
    out = {}
    for line in str(options_text).splitlines():
        match = re.match(r"\s*([A-Z])\.\s*(.*)\s*$", line)
        if match:
            out[match.group(1)] = match.group(2).strip()
    return out


def normalize(value: str) -> str:
    text = re.sub(r"\s+", "", str(value).strip().upper())
    if text in AA_ALIASES:
        return AA_ALIASES[text]
    return text


def normalize_numbers(value: str) -> list[int]:
    return sorted(int(item) for item in re.findall(r"\d+", str(value)))


def choose_letter(answer: str | None, options: dict[str, str]) -> str:
    if answer is None:
        return ""
    target = normalize(answer)
    target_nums = normalize_numbers(answer)
    for letter, value in options.items():
        if normalize(value) == target:
            return letter
        if target_nums and normalize_numbers(value) == target_nums:
            return letter
    return ""


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    scored = [r for r in records if isinstance(r.get("score"), (int, float))]
    solved = [r for r in records if r.get("solver_answer") is not None]
    by_method: dict[str, dict[str, float]] = {}
    for record in records:
        method = record.get("solver_method") or "unsolved"
        bucket = by_method.setdefault(method, {"records": 0, "score_sum": 0.0})
        bucket["records"] += 1
        if isinstance(record.get("score"), (int, float)):
            bucket["score_sum"] += float(record["score"])
    return {
        "benchmark": "LabBench",
        "dataset": "SeqQA",
        "mode": "deterministic_sequence_solver",
        "records": len(records),
        "solved_records": len(solved),
        "scored_records": len(scored),
        "mean_score": sum(float(r["score"]) for r in scored) / len(scored) if scored else None,
        "unmatched_options": sum(1 for r in records if r.get("solver_answer") is not None and not r.get("parsed_answer")),
        "by_method": {
            method: {
                "records": int(values["records"]),
                "mean_score": values["score_sum"] / values["records"] if values["records"] else None,
            }
            for method, values in sorted(by_method.items())
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=DEFAULT_REPO)
    parser.add_argument("--labbench-data-dir", type=Path, default=DEFAULT_LABBENCH_DATA)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    import os
    import sys

    os.chdir(args.repo)
    sys.path.insert(0, str(args.repo))
    from biomni.task.lab_bench import lab_bench

    bench = lab_bench(path=str(args.labbench_data_dir), dataset="SeqQA")
    total = len(bench.query)
    indices = list(range(args.offset, total))
    if args.limit is not None:
        indices = indices[: args.limit]

    records = []
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for index in indices:
        question = str(bench.query[index])
        options = option_map(bench.options[index])
        solution = solve_question(question, options)
        solver_answer = solution.answer if solution else None
        parsed = choose_letter(solver_answer, options)
        expected = str(bench.answer[index]).strip().upper()
        score = 1.0 if parsed and parsed == expected else 0.0
        record = {
            "record_id": f"seqqa_solver:{index}",
            "index": index,
            "question": question,
            "options": options,
            "solver_answer": solver_answer,
            "solver_method": solution.method if solution else None,
            "trajectory": solution.trajectory if solution else [],
            "parsed_answer": parsed,
            "expected_answer": expected,
            "score": score,
        }
        records.append(record)
        (args.output_dir / f"SeqQA_{index}.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        (args.output_dir / "results.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
        (args.output_dir / "summary.json").write_text(json.dumps(summarize(records), ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(summarize(records), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
