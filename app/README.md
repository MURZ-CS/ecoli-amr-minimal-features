# Website Application — Trimming the Genome AMR Predictor

This directory contains the website application code for the *Trimming the Genome* project.

## Overview
The web application provides an interactive diagnostic and research interface to:
1. **Upload & Validate DNA Sequences:** Ingest FASTA nucleotide sequence files containing bacterial *gyrA* and/or *parC* genes.
2. **Automated Sequence Quality Control:** Validate nucleotide characters (A, C, G, T, N), check reading frames, and inspect GC content.
3. **Simulate Real-Time Genome Trimming:** Demonstrate how a 166,538-variant genome is distilled down to 3 minimal QRDR biomarkers in ~2.4 seconds.
4. **Antimicrobial Susceptibility Prediction:** Classify strains as **Ciprofloxacin Resistant** or **Susceptible** with probability scores, log-odds contributions, and mutation codon alignment.
5. **Interactive Mutation Simulator:** Test custom combinations of *parC* S80I, *gyrA* D87N, and *gyrA* S83L.
6. **Benchmark Explorer:** Inspect confusion matrices, PR-AUC sweeps, and baseline performance tables across all models.

## How to Run Locally

From the repository root:
```bash
streamlit run app/app.py
```
Or:
```bash
streamlit run app.py
```

The application will open automatically in your browser at `http://localhost:8501`.

## Demonstration Files
Pre-generated demo files are provided in `../demo/` for testing:
- `demo/sample_resistant_isolate_gyrA_parC.fasta`: DNA sequence of a multi-mutant resistant isolate (*gyrA* S83L, D87N + *parC* S80I).
- `demo/sample_susceptible_isolate_gyrA_parC.fasta`: DNA sequence of a wild-type susceptible isolate (reference alleles).
- `demo/sample_borderline_isolate_gyrA_parC.fasta`: DNA sequence with a single mutation (*gyrA* S83L alone).
- `demo/sample_resistant_isolate_genome.csv`: Whole-genome variant table with 1,232 mutations.
- `demo/sample_susceptible_isolate_genome.csv`: Whole-genome variant table with 1,266 mutations without QRDR variants.
