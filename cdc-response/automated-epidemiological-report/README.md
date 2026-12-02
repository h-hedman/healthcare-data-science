# Automated Surveillance Reporting

An R reporting tool for converting line-listed surveillance data into summaries, visualizations, and PDF reports. The original tool was developed during a CDC emergency response for field environments with limited connectivity.

## Approach

The Shiny interface accepts case data, supports filtering and preview, and generates a report. Summaries include disease trends, demographic information, and condition-level alerts.

## Data and outputs

The public folder includes [`demo_infectious_cases.csv`](demo_infectious_cases.csv), a synthetic data generator, and example PDF reports. Historical response context and the public demonstration should be considered separately.

## Code

- `app_automated_epi_report.R`: Shiny interface and reporting workflow.
- `epi_report_dummy_data_generator.R`: generates example data.
- `id_automation_report.R`: related report-generation code.

The Shiny app uses R packages including `shiny`, `dplyr`, `zoo`, `ggplot2`, `ggpubr`, `readr`, `readxl`, and `viridis`. Review the script and its dependencies before running; a fully pinned environment is not provided.
