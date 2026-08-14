#!/usr/bin/env python3
"""
K-mer Generator v3.0 — Memory-Optimised Edition
Designed for low-RAM systems (8 GB / i5).

Key Optimisations vs v2.0:
  ✓ all_kmers NEVER passed to workers → eliminates N × 115 KB pickle overhead
  ✓ Generator-based FASTA reading → sequences never fully loaded into RAM
  ✓ pool.imap (lazy) instead of pool.map (greedy) → results streamed one-by-one
  ✓ Direct CSV/TSV streaming → no full DataFrame ever built in RAM
  ✓ Regex-based valid-base filtering → faster k-mer counting
  ✓ Periodic gc.collect() to aggressively free memory
  ✓ Worker count capped safely for 8 GB RAM
"""

import itertools
import multiprocessing as mp
from collections import Counter
from Bio import SeqIO
import os
import gc
import csv
import re

# --------------------------------------------------
# Constants — tune these for your system
# --------------------------------------------------
IMAP_CHUNKSIZE  = 50    # Jobs sent to each worker per batch (lower = less RAM)
PROGRESS_EVERY  = 100   # Print progress every N sequences
MAX_SAFE_CORES  = 3     # Hard cap for 8 GB RAM (each worker ~50 MB overhead)


# --------------------------------------------------
# Generate all possible k-mers (main process only)
# --------------------------------------------------
def generate_all_kmers(k):
    """Generate all 4^k DNA k-mers. Called ONCE in main process only."""
    return [''.join(x) for x in itertools.product('ATCG', repeat=k)]


# --------------------------------------------------
# Enzyme name matching — used to build the Label column
# --------------------------------------------------
# Canonical enzyme name -> (full-name synonyms, short/ambiguous gene-symbol synonyms).
# Full-name synonyms are unambiguous and always trusted.
# Short gene symbols (e.g. "pnp", "nfsA") are also used by unrelated genes in
# some organisms, so they're only trusted when a CONFIRM_WORD for that enzyme
# also appears in the protein/function text — e.g. "pnp" alone is not enough,
# but "pnp" + "phosphorylase" together is.
ENZYME_FULL_NAMES = {
    "Azoreductase":                    ["azoreductase"],
    "Nitroreductase":                  ["nitroreductase"],   # generic fallback (no A/B gene symbol found)
    "Beta-glucuronidase":              ["beta-glucuronidase", "beta glucuronidase"],
    "Tyrosine decarboxylase":          ["tyrosine decarboxylase"],
    "Purine nucleoside phosphorylase": ["purine nucleoside phosphorylase"],
}

ENZYME_GENE_SYMBOLS = {
    "Azoreductase":                    ["azoR"],
    "Nitroreductase_A":                ["nfsA"],
    "Nitroreductase_B":                ["nfsB"],
    "Beta-glucuronidase":              ["gusb", "uidA"],
    "Tyrosine decarboxylase":          ["tyrDC"],
    "Purine nucleoside phosphorylase": ["pnp", "punA", "deoD"],
}

# Word that must also appear in the function/protein text to confirm a
# short gene-symbol match (guards against unrelated genes reusing the symbol).
ENZYME_CONFIRM_WORD = {
    "Azoreductase":                    "azoreductase",
    "Nitroreductase_A":                "nitroreductase",
    "Nitroreductase_B":                "nitroreductase",
    "Beta-glucuronidase":              "glucuronidase",
    "Tyrosine decarboxylase":          "decarboxylase",
    "Purine nucleoside phosphorylase": "phosphorylase",
}


def _compile_word_patterns(term_dict):
    return {
        enzyme: [re.compile(r'\b' + re.escape(term) + r'\b', re.IGNORECASE) for term in terms]
        for enzyme, terms in term_dict.items()
    }


_FULL_NAME_PATTERNS = _compile_word_patterns(ENZYME_FULL_NAMES)
_GENE_SYMBOL_PATTERNS = _compile_word_patterns(ENZYME_GENE_SYMBOLS)
_CONFIRM_PATTERNS = {
    enzyme: re.compile(r'\b' + re.escape(word) + r'\b', re.IGNORECASE)
    for enzyme, word in ENZYME_CONFIRM_WORD.items()
}


def match_enzyme_label(gene_name, function_name, full_description):
    """
    Determines the enzyme label for a sequence using two passes:
      1. Specific short gene symbol (e.g. "nfsA", "pnp") found → only trusted
         if the enzyme's confirm word (e.g. "nitroreductase", "phosphorylase")
         also appears in the protein/function text — this both guards against
         unrelated genes reusing the symbol AND lets closely related variants
         (e.g. Nitroreductase_A vs Nitroreductase_B) be told apart.
      2. Full/generic enzyme name found anywhere in gene/protein/description
         → used as a fallback when no specific gene symbol was identified.
    Returns the canonical class name, or "Unknown" if nothing matches.
    """
    combined = " ".join(t for t in (gene_name, function_name, full_description) if t)

    # Pass 1: specific gene-symbol matches, gated by a confirming keyword
    for enzyme, patterns in _GENE_SYMBOL_PATTERNS.items():
        if any(p.search(combined) for p in patterns):
            if _CONFIRM_PATTERNS[enzyme].search(function_name or ""):
                return enzyme

    # Pass 2: fallback to unambiguous full-name matches
    for enzyme, patterns in _FULL_NAME_PATTERNS.items():
        if any(p.search(combined) for p in patterns):
            return enzyme

    return "Unknown"


def parse_kegg_header(description):
    """
    Parses a KEGG-style header, e.g.:
    'eco:b0851 K10678 nitroreductase [EC:1.-.-.-] | (RefSeq) nfsA;
     NADPH-dependent nitro/quinone reductase NfsA (N)'

    Returns (identifier, short_function, full_function_text):
      identifier         = full KEGG gene ID, e.g. 'eco:b0851' (first token, verbatim)
      short_function      = just the short gene/function name, e.g. 'nitroreductase' —
                             everything after the KO number up to (but not including)
                             the '[EC:...]' bracket or the '|' separator, whichever
                             comes first. This is what goes in the Function column.
      full_function_text  = everything after the KO number, EC bracket and any
                             RefSeq/gene-symbol annotation included. Not shown in the
                             output, but used internally for Class matching so gene
                             symbols like 'nfsA' appearing later in the header are
                             still detected.
    """
    description = description.strip()
    if not description:
        return "unknown", "", ""

    tokens = description.split(None, 2)  # [identifier, maybe-KO, rest]
    identifier = tokens[0]

    if len(tokens) == 1:
        return identifier, "", ""

    if re.fullmatch(r'K\d{5}', tokens[1]):
        # tokens[1] is a real KO number — function text is whatever follows it
        full_function_text = tokens[2] if len(tokens) > 2 else ""
    else:
        # No KO number present — treat everything after the identifier as function text
        full_function_text = description[len(identifier):].strip()

    # Short display name: cut at the first "[EC:" bracket or "|" separator
    short_function = re.split(r'\[EC:|\|', full_function_text, maxsplit=1)[0].strip()

    return identifier, short_function, full_function_text


# --------------------------------------------------
# Worker function — NO all_kmers in args (key optimisation)
# --------------------------------------------------
def count_kmers_worker(args):
    """
    Lightweight worker — receives only sequence data, not the k-mer list.

    Args tuple: (seq_str, description, k, overlap)

    Returns: (organism_name, function_name, enzyme_label, counts_dict)
        counts_dict is SPARSE — only non-zero k-mers stored.
        This drastically reduces memory vs returning 16,384-key dicts.
    """
    seq_str, description, k, overlap = args

    try:
        return _count_kmers_worker_inner(seq_str, description, k, overlap)
    except Exception as e:
        # Never let one bad record kill the whole pool.imap stream —
        # surface it clearly instead, tagged with the offending header.
        return (
            "ERROR",
            description[:120] if description else "<no description>",
            f"WORKER_EXCEPTION: {type(e).__name__}: {e}",
            {}
        )


def _count_kmers_worker_inner(seq_str, description, k, overlap):
    seq = seq_str.upper()
    counts = Counter()

    # --- Optimised counting: use regex to skip invalid-base regions ---
    # Instead of checking each k-mer character-by-character,
    # extract only valid (ATCG-only) stretches first, then slide through them.
    valid_chunks = re.findall(r'[ATCG]+', seq)

    for chunk in valid_chunks:
        if len(chunk) < k:
            continue
        if overlap:
            # Sliding window: 1 base at a time
            for i in range(len(chunk) - k + 1):
                counts[chunk[i:i + k]] += 1
        else:
            # Non-overlapping: jump k bases at a time
            for i in range(0, len(chunk) - k + 1, k):
                counts[chunk[i:i + k]] += 1

    # --- Parse FASTA header (KEGG-style) ---
    identifier, short_function, full_function_text = parse_kegg_header(description)

    # --- Determine Class label by scanning the full function text / description ---
    label = match_enzyme_label("", full_function_text, description)

    # Return sparse dict — only k-mers that actually appeared
    return identifier, short_function, label, dict(counts)


# --------------------------------------------------
# Generator: lazily stream FASTA jobs
# --------------------------------------------------
def job_generator(fasta_files, k, overlap):
    """
    Yields one lightweight job tuple per sequence.
    FASTA files are read one record at a time — never fully loaded into RAM.
    """
    for fasta in fasta_files:
        if not os.path.isfile(fasta):
            print(f"   ⚠️  Skipping missing file: {fasta}")
            continue
        try:
            for record in SeqIO.parse(fasta, "fasta"):
                # Pass only primitive types — fast pickling, tiny memory footprint
                yield (str(record.seq), record.description, k, overlap)
        except Exception as e:
            print(f"   ⚠️  Error reading {fasta}: {e!r} — skipping rest of this file.")
            continue


# --------------------------------------------------
# Welcome banner
# --------------------------------------------------
def print_banner():
    print()
    print("=" * 60)
    print("🧬  K-mer Generator v3.0  —  Memory-Optimised Edition")
    print("=" * 60)
    print("   ✓ Streaming FASTA reader   → low RAM usage")
    print("   ✓ No all_kmers in workers  → cuts pickle overhead")
    print("   ✓ Lazy pool.imap           → no full result buffer")
    print("   ✓ Direct CSV/TSV stream    → no DataFrame in RAM")
    print("   ✓ Regex-based kmer count   → faster invalid-base skip")
    print("=" * 60)
    print()


# --------------------------------------------------
# Main
# --------------------------------------------------
def main():
    print_banner()

    # --- User Inputs ---
    fasta_list_file = input("📂  Enter txt file containing FASTA filenames: ").strip()
    k               = int(input("🔬  Enter k-mer size: "))
    overlap_choice  = input("🔁  Overlapping k-mers? (yes/no): ").strip().lower()
    overlap         = overlap_choice in ["yes", "y"]
    ncores          = int(input(f"⚡  Number of CPU cores (recommended: 2, max safe: {MAX_SAFE_CORES}): "))
    output_format   = input("💾  Output format (csv / tsv): ").strip().lower()

    # Safety cap — prevent RAM exhaustion from too many worker processes
    ncores = min(ncores, MAX_SAFE_CORES)
    print(f"\n   ℹ️  Using {ncores} worker(s) — capped for 8 GB RAM safety.")

    # --- Generate all k-mers ONCE in main process ---
    print(f"\n⏳  Generating all {k}-mers...")
    all_kmers  = generate_all_kmers(k)
    num_kmers  = len(all_kmers)
    print(f"   Total {k}-mers: {num_kmers:,}")
    print(f"   Output columns: {num_kmers + 3:,}  (Identifier + Function + kmers + Class)")

    # --- Read FASTA file list ---
    try:
        with open(fasta_list_file) as f:
            fasta_files = [line.strip() for line in f if line.strip()]
    except FileNotFoundError:
        print(f"\n❌  File not found: {fasta_list_file}")
        return

    if not fasta_files:
        print("❌  No FASTA files found in list!")
        return

    print(f"\n   Found {len(fasta_files)} FASTA file(s) in list.")

    # --- Setup output file and write header immediately ---
    sep    = '\t' if output_format == 'tsv' else ','
    ext    = 'tsv' if output_format == 'tsv' else 'csv'
    outfile = f"kmer_k{k}_dataset.{ext}"

    header = ["Identifier", "Function"] + all_kmers + ["Class"]

    with open(outfile, 'w', newline='') as f:
        writer = csv.writer(f, delimiter=sep)
        writer.writerow(header)

    print(f"\n✅  Output file created: {outfile}")
    print(f"⏳  Processing sequences in streaming mode...\n")

    # --- Stream processing: imap + direct CSV write ---
    processed = 0
    gen = job_generator(fasta_files, k, overlap)

    with open(outfile, 'a', newline='') as f:
        csv_writer = csv.writer(f, delimiter=sep)

        with mp.Pool(processes=ncores) as pool:
            for identifier, function_name, label, counts in pool.imap(
                count_kmers_worker,
                gen,
                chunksize=IMAP_CHUNKSIZE     # Controls how many jobs are in-flight
            ):
                if identifier == "ERROR":
                    print(f"   ⚠️  Skipped a record — {label}\n      header: {function_name}")
                    continue

                # Build row using sparse counts dict — O(16,384) lookup, no full dict needed
                row = (
                    [identifier, function_name] +
                    [counts.get(km, 0) for km in all_kmers] +
                    [label]
                )
                csv_writer.writerow(row)
                processed += 1

                # Progress + memory cleanup
                if processed % PROGRESS_EVERY == 0:
                    print(f"   ✅  {processed:,} sequences processed...")
                    gc.collect()   # Aggressively free unused memory

    print(f"\n🎉  All done! Enjoy your k-mer analysis!")
    print(f"   📄 File    : {outfile}")
    print(f"   📊 Rows    : {processed:,}")
    print(f"   📊 Columns : {num_kmers + 3:,}\n")


if __name__ == "__main__":
    main()
