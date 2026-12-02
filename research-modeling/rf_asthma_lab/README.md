# Occupational Exposure: Classification on Synthetic Data

A classification study using simulated occupational exposure and respiratory symptom data. [Read the preprint](https://www.medrxiv.org/content/10.1101/2025.11.25.25341001v1).

## Approach

Generate a synthetic cohort using assumptions informed by [Vizcaya et al. (2011)](https://pubmed.ncbi.nlm.nih.gov/21558474/). Build exposure and interaction features, then compare decision trees, random forest, gradient boosting, and XGBoost using classification metrics, cross-validation, calibration, and threshold analysis.

## Data and outputs

The outcomes and exposures are simulated. Model patterns reflect the data-generation assumptions and should not be interpreted as independent evidence of real-world exposure effects or clinical performance. See the preprint for the full analysis and limitations.

## Code

- [`src/01_asthma_data_simulation.py`](src/01_asthma_data_simulation.py): synthetic cohort generation.
- [`src/02_classification_analysis.py`](src/02_classification_analysis.py): feature preparation and model evaluation.
- [`src/README.md`](src/README.md): additional script notes.

Review dependencies and data paths before running; a pinned environment is not provided.
