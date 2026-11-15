# Archive — Earlier Notebook Versions

This folder keeps copies of the earlier notebooks that were replaced during development.
They are here for reference only and are **not part of the active pipeline**.

| File | What it was | Why we replaced it |
|------|-------------|-------------------|
| `01_cleaning_legacy.ipynb` | First attempt at label cleaning | The logic was correct but incomplete -- missing the pre-dedup conflict resolution and attrition logging. Replaced by `01_label_cleaning.ipynb`. |
| `02_eda_legacy.ipynb` | Early EDA on raw labels | Was running on raw labels before feature extraction. The new `05_eda.ipynb` runs on the actual feature matrix and includes population structure. |
| `03_preprocessing_legacy.ipynb` | Scaling/preprocessing experiments | Replaced by the formal scaling decision in `06_scaling_and_insights.ipynb` and sample QC in `04_feature_cleaning_and_sample_qc.ipynb`. |
| `06_eda_legacy.ipynb` | A mid-project EDA draft | This was an intermediate version written while we were still figuring out what plots we needed. Superseded by the final `05_eda.ipynb`. |

> **Note:** These were removed from the main tree in the commits
> *"Remove superseded trimethoprim pipeline and legacy notebooks"* and
> *"Clean up legacy EDA generator script and temporary notebook"*.
> Recovered here for completeness. Do not re-run them -- paths and data formats have changed.

