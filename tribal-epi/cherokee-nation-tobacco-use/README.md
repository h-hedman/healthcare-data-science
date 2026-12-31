# Tobacco-use surveillance: reproducible R workflow

A concise, reusable R workflow adapted from a 2023 descriptive epidemiology project supporting Cherokee Nation public health tobacco-use reporting. The demonstration reproduces the analytical workflow with **entirely fictional data**; it is not an official report and does not present Cherokee Nation findings.

## Quick start

Requirements: R 4.0 or later (tested with R 4.5.3). RStudio is optional. Only base R packages are used; there are no additional package installations.

1. Open `analysis.R` in RStudio and leave `USE_SYNTHETIC_DATA <- TRUE`.
2. Click **Source**. Alternatively, from the project folder, run:

   ```sh
   Rscript analysis.R
   ```

3. Open `outputs/synthetic/` to view the generated tables, figures and run metadata.

The synthetic mode requires no input files. A fixed seed (`2023`) makes the fictional inputs reproducible. Input data are generated in memory, not downloaded or committed.

## Workflow and outputs

| Output | Description |
| --- | --- |
| `parsed_survey_summary.csv` | Reported counts, percentages and interval bounds parsed from formatted summary strings; unparsed rows are flagged. |
| `adult_survey_summary.csv` | Adult tobacco-use and cessation summaries formatted for review. |
| `state_adult_indicators.csv` | State-style adult indicator summaries with the reported count and percentage. |
| `youth_survey_summary.csv` | Youth survey summaries using the supplied reported percentages and counts. |
| `current_use_by_*.png` | Current tobacco-use prevalence by sex, age group and area, separated by reporting period. |
| `run_metadata.txt` | Data mode, seed, and R session information. |

The code validates required columns, permissible numeric ranges and duplicate plotting keys. It preserves source-reported percentages, rounds them to one decimal place for display, and formats the paired reported count and percentage. The count's definition varies by source; `n_prev` is a display field, not a new prevalence estimate. Missing percentages are not interpreted as zero. Synthetic interval bounds are fictional placeholders, not survey-weighted confidence intervals. No survey weights, statistical inference, or changes to official estimates are introduced.

## Authorized local-data mode

Only team members with the appropriate authorization should use this mode. The following legacy inputs contain summarized records and require separate access; **none are included in this repository**.

| Input CSV (legacy name) | Required fields |
| --- | --- |
| `compiled_cn_survey_data.csv` | `outcome_type`, `tobacco_use`, `category`, `subcategory`, `raw_string` |
| `cn_tob_data_2023-09-27.csv` | `sample_size`, `mean_percentage` (other source columns are retained) |
| `cn_data_current_use_ggplot_ready.csv` | `demographic`, `sub_demo`, `indicator`, `prevalance`, `year` |
| `Compiled_OK_Department_Health_Data_2023-09-15.csv` | `Indicator Count Value`, `Indicator Rate Value` |
| `YRBS_OK_2019_2021_2023-09-17.csv` | `ai_an_sample_size`, `ai_an_proportion` |

The current-use input recognizes `sex`, `age_group` and `county` demographics, and `smoking`, `ecig`, and `smokeless` product indicators. The input spelling `prevalance` is retained for legacy compatibility. Percentages must be expressed on a 0-100 scale. Input files are read as CSVs; the original workbook compilation and official survey estimation steps are not part of this workflow.

In a local RStudio session, set the input and output directories in the Console, using existing secure folders **outside any Git working tree**:

```r
Sys.setenv(CN_DATA_DIR = "C:/path/to/authorized-inputs")
Sys.setenv(CN_OUTPUT_DIR = "C:/path/to/secure-outputs")
```

Then change the local copy of `USE_SYNTHETIC_DATA` to `FALSE` and source the script. Keep restricted inputs and outputs in different folders, and never commit this private configuration or any resulting tables or figures. Review flagged raw summary strings locally before relying on them. Return the switch to `TRUE` when finished.

## Data governance

Cherokee Nation data and restricted project materials are not redistributed. No survey records, real estimates, real output figures, internal reports, or derived datasets are included. Synthetic values are independently invented, and synthetic geographic labels are fictional. All generated outputs are labeled with their data mode and excluded from version control by an explicit allowlist.

This code demonstration is distinct from the original report; it does not imply official endorsement or permission to access source data. Any use of restricted data must follow the applicable authorization and data-governance requirements. Do not interpret the fictional demo results as findings about Cherokee Nation, American Indian or Alaska Native populations, or any actual communities.
