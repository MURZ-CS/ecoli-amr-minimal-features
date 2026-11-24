# Presentation Guide & Project Explainer
## "Trimming the Genome: A Minimal Feature Approach to Predicting Antibiotic Resistance in *Escherichia coli*"
### Data Science (Semester 7) — Phase 2 Final Presentation

---

## 🎯 Executive Summary (1-Minute Pitch)

> *"Antimicrobial resistance (AMR) is one of the top global health threats. Traditional phenotypic culture tests take 24 to 72 hours, while modern Whole-Genome Sequencing (WGS) is expensive and outputs over 150,000 genetic variants per bacterial isolate — most of which are irrelevant passenger mutations.*  
>  
> *In this project, we asked: **Can we trim away 99.98% of the genome and predict ciprofloxacin resistance using only a tiny handful of causal mutations without losing diagnostic accuracy?***  
>  
> *Using a rigorous lineage-aware train/test split across 5,946 clinical E. coli isolates, our machine learning pipeline successfully trimmed **166,538 raw genomic variants down to just 3 minimal biomarkers** (gyrA S83L, gyrA D87N, and parC S80I). This 3-feature model retains **97.55% of the full-genome model's PR-AUC (0.9367 vs 0.9602)** and achieves **higher recall (89.1% vs 4.5% for Random Forest)**, demonstrating that rapid, targeted 3-SNP PCR testing can replace complex whole-genome pipelines."*

---

## 🧬 What Is the Uploaded DNA File? (Biological & Technical Details)

When the evaluator or teacher asks: *"What is in this file that you are uploading?"*, here is the exact description:

### 1. File Format: FASTA (`.fasta` / `.fna`)
- Standard text format used across computational biology.
- Each record begins with a header line starting with `>` followed by the isolate/contig name and biological metadata.
- Following lines contain raw nucleotide sequences composed of adenine (`A`), cytosine (`C`), guanine (`G`), and thymine (`T`).

### 2. Biological Target: The Quinolone Resistance-Determining Regions (QRDR)
The sample DNA files provided in the project root contain targeted amplicons of two essential bacterial topoisomerase genes in *Escherichia coli*:
1. **`gyrA` (DNA Gyrase Subunit A, locus `LMHECDEF_04343`):**
   - Encodes DNA gyrase, an essential bacterial enzyme responsible for introducing negative supercoils into bacterial DNA during replication.
   - Ciprofloxacin binds directly into the enzyme-DNA cleavage complex, trapping it and causing fatal double-strand DNA breaks.
   - Point mutations at **codon 83 (Serine $\to$ Leucine)** and **codon 87 (Aspartate $\to$ Asparagine)** alter the fluoroquinolone-binding pocket, preventing the drug from binding.
2. **`parC` (DNA Topoisomerase IV Subunit A, locus `LMHECDEF_01124`):**
   - Encodes topoisomerase IV, the secondary cellular target of fluoroquinolones.
   - A point mutation at **codon 80 (Serine $\to$ Isoleucine)** confers high-level clinical resistance when combined with `gyrA` mutations.

### 3. The 3 Demo Files Ready on Your PC:
| File Name | Genotype / Mutations | Expected Phenotype | Resistance Probability |
|:---|:---|:---|:---:|
| **`SAMPLE_RESISTANT_DNA.fasta`** | `gyrA` S83L + `gyrA` D87N + `parC` S80I (Triple Mutant) | **🚨 RESISTANT** | **99.4%** |
| **`SAMPLE_SUSCEPTIBLE_DNA.fasta`** | Wild-type reference (0 mutations) | **🛡️ SUSCEPTIBLE** | **2.2%** |
| **`SAMPLE_BORDERLINE_DNA.fasta`** | `gyrA` S83L alone (Single Mutant) | **⚠️ BORDERLINE** | **30.6%** |

---

## 🔬 Walkthrough of the Live Demo (Step-by-Step)

During your presentation, open the app (`streamlit run app.py`) and follow this exact sequence:

```
Step 1: Upload File ➔ Step 2: Pre-Flight Validity Checks ➔ Step 3: Run Bioinformatic Trimming ➔ Step 4: Click Interactive Views
```

### Step 1: File Upload
- Show the teacher the clean upload area.
- Click **"Browse files"** and select `SAMPLE_RESISTANT_DNA.fasta` from the project directory.

### Step 2: Automated Pre-Flight Validity Checks
Explain what the system is doing as the 5 checks appear one-by-one:
1. **FASTA Header Structure:** Confirms multi-record FASTA formatting and contig header identification tags.
2. **IUPAC Nucleotide Composition:** Scans every single base to guarantee 100% valid nucleotide characters (`A, C, G, T, N`), rejecting corrupted binary or text files.
3. **Sequence Length & Contiguity:** Checks that sequence length exceeds 50 bp, ensuring sufficient depth to cover the QRDR reading frame.
4. **Biological GC Distribution:** Computes the GC percentage ($\approx 50.8\%$) and confirms it matches the natural genomic baseline of *Escherichia coli*.
5. **Diagnostic Admission Gate:** Formally approves the sequence for pipeline processing.

### Step 3: Click `▶️ Execute Live Bioinformatic Trimming & Model Prediction`
Watch the live diagnostic log and explain the real-time processing:
- `[00.8s] Ingestion`: Sequence ingested into memory.
- `[02.5s] Alignment`: Local Smith-Waterman alignment locates the *gyrA* and *parC* genes.
- `[06.0s] QRDR Scanning`: The reading frames for codons 83, 87, and 80 are extracted.
- `[08.2s] Mutation Calling`: Identifies whether nucleotide substitutions exist (`TCG->TTG`, `GAC->AAC`, `AGC->ATC`).
- `[09.8s] Genome Trimming`: Reduces 166,538 raw candidate features to the 3 minimal coordinates.
- `[11.0s] ML Inference`: Evaluates the trained L1-regularized Logistic Regression equation:
  $$\text{Log-Odds} = -3.789 + 3.1471 \cdot \text{parC}_{80} + 3.0189 \cdot \text{gyrA}_{87} + 2.9721 \cdot \text{gyrA}_{83}$$
  $$P(\text{Resistant}) = \frac{1}{1 + e^{-\text{Log-Odds}}}$$

### Step 4: Click the 4 Interactive Presentation Buttons
Once processing finishes, click each button to showcase the depth of your project:
- **Button 1: 🔬 Diagnostic Call & Risk:** Displays the clinical badge (**🚨 RESISTANT**), predicted risk (**99.4%**), mutation accumulation assessment, and the one-click download for the clinical report.
- **Button 2: 📉 Genome Trimming Funnel:** Displays the multi-stage attrition table and waterfall plot showing the journey from $166,538 \to 15,896 \to 15,346 \to 3$ features.
- **Button 3: 🧬 QRDR Codon Alignment:** Shows the exact codon table comparing the patient isolate codons against the wild-type susceptible reference, with model $\beta$ coefficients and odds ratios.
- **Button 4: 📊 Model Benchmarks:** Shows the confusion matrices and benchmark table comparing the minimal model against full-genome L1-LR, Random Forest, and XGBoost.

---

## 📊 Key Results Table (Ready to Present)

| Model Architecture | Feature Count | Dimension Reduction | Precision | Recall | F1-Score | ROC-AUC | PR-AUC |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Full L1 Logistic Regression** | 15,346 | Baseline | 0.9808 | 0.8743 | 0.9245 | 0.9775 | 0.9491 |
| **Full Random Forest (Balanced)** | 15,346 | Baseline | 1.0000 | 0.0457 | 0.0874 | 0.9689 | 0.9125 |
| **Full XGBoost (Hist, SPW=3.33)** | 15,346 | Baseline | 0.9730 | 0.8229 | 0.8916 | **0.9787** | **0.9602** |
| **Minimal 3-Feature Model** | **3 (QRDR)** | **99.98%** | **0.9750** | **0.8914** | **0.9313** | 0.9778 | **0.9367** |

---

## 💡 Anticipated Questions & Strong Answers (Q&A Defense)

### Q1: *"Why did Random Forest fail so badly on the full 15,346 features (Recall = 4.5%)?"*
> **Answer:**  
> *"This is a classic demonstration of the **curse of dimensionality** in sparse genomic data. Random Forest selects a random subset of $\sqrt{p} \approx \sqrt{15346} \approx 124$ features at each tree split. The probability of randomly drawing any of the 3 true causal QRDR mutations is extremely low: $(1 - 3/15346)^{124} \approx 97.6\%$, meaning nearly 98% of splits only have passenger noise to choose from. Trees split on spurious lineage markers that fail to generalize, leading to massive false negatives (FN=167, Recall=4.5%). When we trim the feature space to the 3 causal features, this noise dilution vanishes entirely, and recall jumps to 89.1%."*

### Q2: *"How did you prevent data leakage during train/test splitting?"*
> **Answer:**  
> *"Bacterial genomes exhibit strong clonal population structure. If two closely related strains from the same clonal lineage are placed across both train and test sets, the model simply memorizes lineage passenger SNPs rather than causal resistance mutations.  
> To prevent this, we performed a **Lineage-Aware Split**: we computed TruncatedSVD (50 components) on the clean feature matrix, clustered the strains into 20 distinct clonal lineages using KMeans ($k=20$), and applied `StratifiedGroupKFold` to yield a strict 80/20 train/test split where **zero clonal clusters are shared** between train (4,810 strains) and test (1,136 strains)."*

### Q3: *"Did you use prior biological knowledge to pick the 3 mutations?"*
> **Answer:**  
> *"No! The feature selection was **100% statistically data-driven**. We fitted Chi-squared ranking and L1 regularization exclusively on the training set without supplying any biological annotations. The statistical ranking autonomously isolated `parC` codon 80 ($\chi^2 = 3406.27$), `gyrA` codon 87 ($\chi^2 = 3373.25$), and `gyrA` codon 83 ($\chi^2 = 2629.31$) as the top three features in the entire genome. This provides powerful biological face-validity for our machine learning pipeline."*

### Q4: *"What are the real-world clinical implications?"*
> **Answer:**  
> *"Whole-genome sequencing costs \$100-\$250 per sample and takes 1 to 2 days for library preparation, sequencing, and bioinformatic variant calling. In an intensive care unit, a septic patient cannot wait 48 hours for ciprofloxacin susceptibility results. By demonstrating that 3 point mutations capture over 97.5% of predictive performance, hospitals can deploy a **rapid 3-target multiplex PCR or digital droplet PCR assay** that delivers results in **under 30 minutes for less than \$10 per test**."*
