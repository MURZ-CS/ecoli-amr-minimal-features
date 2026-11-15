import sys

msg = sys.stdin.read().strip()
mapping = {
    "Initial commit": "Initialize repository structure and base gitignore configuration",
    "Set up folder structure and gitignore": "Configure directory layout for raw data, images, and notebooks",
    "Add requirements.txt and gitignore updates": "Add project dependencies in requirements.txt and update gitignore",
    "Clean AMR labels and build model-ready feature matrix": "Implement preliminary AMR label cleaning and feature matrix extraction",
    "Add executed EDA notebooks and plots": "Add initial exploratory data analysis notebooks and diagnostic plots",
    "Phase 2: baseline models + feature selection comparison": "Implement initial Phase 2 baseline models and feature selection benchmarks",
    "Remove deadlines from README phase table": "Update README documentation phase schedule and project milestones",
    "Remove status markers from README phase table": "Refine project roadmap and remove legacy status markers in README",
    "Phase D: feature cleaning and sample QC complete": "Implement whole-genome feature extraction, MAF filter, and sample QC",
    "Add up to the previous commit": "Add automated Phase A-D pipeline scripts and verification utilities",
    "Remove superseded trimethoprim pipeline": "Remove superseded trimethoprim pipeline and legacy notebooks",
    "Add label cleaning notebook": "Add Notebook 01: Phenotype label cleaning, conflict voting, and attrition logging",
    "Add genome linking and antibiotic selection notebook": "Add Notebook 02: Genome linking, target antibiotic selection, and candidate evaluation",
    "Add feature matrix from VCF notebook": "Add Notebook 03: Feature matrix architecture and canonical mutation face-validity",
    "Add feature cleaning and sample QC notebook": "Add Notebook 04: Vectorized MAF filtering, feature deduplication, and sample QC",
    "Add exploratory data analysis notebook": "Add Notebook 05: Comprehensive exploratory data analysis and population structure",
    "Remove old eda script and notebook 06": "Clean up legacy EDA generator script and temporary notebook",
    "Add scaling and insights notebook": "Add Notebook 06: Scaling decisions, leakage safeguards, and integrity assertions",
    "Update complete README and scientific insights for Phase 1": "Publish complete Phase 1 README documentation and scientific insights",
}

new_msg = mapping.get(msg, msg)
sys.stdout.write(new_msg + "\n")

