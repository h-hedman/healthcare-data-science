# FluSurv-NET: Longitudinal Surveillance Analysis

An analysis of influenza hospitalization rates across 16 seasons (2009–2025), examining patterns before, during, and after pandemic disruption. [Read the preprint](https://www.medrxiv.org/content/10.64898/2026.03.15.26348430v1).

## Approach

Prepare and stratify public surveillance data; compare epidemiological phases with descriptive statistics, regression and bootstrapped rate ratios; and explore seasonal decomposition, forecasting, and anomaly detection. Sensitivity analyses are included in the modeling workflow.

## Data and outputs

The source is [CDC FluSurv-NET](https://www.cdc.gov/fluview/overview/influenza-hospitalization-surveillance.html), with rates stratified by demographic and surveillance categories. Scripts produce analytic datasets, manuscript figures, and model summaries. See the preprint for study definitions, findings, and limitations.

## Code

The numbered Python scripts in [`src/`](src/) cover exploration, cleaning, statistical analyses, figures, and modeling. Dependencies include pandas, NumPy, SciPy, statsmodels, Prophet, scikit-learn, Matplotlib, and seaborn. Review input paths and script dependencies before running; a pinned environment is not provided.
