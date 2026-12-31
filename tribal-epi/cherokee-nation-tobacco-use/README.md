# Cherokee Nation tobacco-use surveillance

Reproducible R workflow for descriptive tobacco-use reporting, adapted from a 2023 epidemiology project supporting Cherokee Nation Public Health. Designed for public health analysts to generate standardized survey summary tables and demographic prevalence figures from prepared inputs.

**Public release: code and synthetic data generation only.** No actual Cherokee Nation data, estimates, internal reports, or original figures are included. The synthetic demonstration reproduces the workflow, not the original findings.

## Quick start

**Requirements:** R 4.0 or later (tested with R 4.5.3); RStudio is optional. No external R packages, data downloads, or additional setup are required for synthetic mode.

1. Download or clone the repository and open [`analysis.R`](analysis.R) in RStudio.
2. Leave `USE_SYNTHETIC_DATA <- TRUE` and click **Source**.
3. Open the generated `outputs/synthetic/` directory to review the tables, figures, and run metadata.

Alternatively, from this project directory, run:

```sh
Rscript analysis.R
```

Synthetic inputs are generated in memory using a fixed random seed (`2023`). The script uses the legacy input structures but generates all sample values independently, without reading, sampling from, or calibrating to actual survey data.

## Analysis workflow

1. Generate synthetic inputs or load authorized local CSV files.
2. Validate required fields, numeric ranges, and unique demographic/product/period keys.
3. Parse reported summary strings and format reported counts and percentages.
4. Generate current-use prevalence figures by sex, age group, area, and reporting period.
5. Export labeled tables, figures, and R session metadata.

### Generated outputs

| File | Contents |
| --- | --- |
| `parsed_survey_summary.csv` | Parsed reported counts, percentages, and interval bounds. Unparsed rows are flagged for review. |
| `adult_survey_summary.csv` | Adult tobacco-use and cessation summaries. |
| `state_adult_indicators.csv` | State-style adult indicator summaries, including reported counts and percentages. |
| `youth_survey_summary.csv` | Youth survey summaries using supplied reported counts and percentages. |
| `current_use_by_*.png` | Current-use prevalence figures stratified by sex, age group, or area, with separate figures for each reporting period. |
| `run_metadata.txt` | Data mode, random seed, and R session information for reproducibility. |

All outputs are generated locally and explicitly labeled `SYNTHETIC` or `RESTRICTED LOCAL DATA`. They are excluded from version control by the project's `.gitignore` allowlist.

### Analytical scope

The workflow is descriptive: it retains source-reported percentages, rounds them to one decimal place for presentation, and pairs them with the corresponding reported count in `n_prev`. Count definitions may differ by source; this field is for display and is not a newly calculated prevalence estimate. Missing estimates remain missing rather than being treated as zero.

The script does not reproduce original survey estimation, workbook compilation, weighting, or statistical inference. Synthetic interval bounds are illustrative placeholders, not survey-weighted confidence intervals. Review flagged summary strings and source-specific definitions before using authorized outputs for reporting.

## Authorized local-data mode

Analysts with appropriate data access can run the same workflow using the prepared legacy CSV inputs. The public repository does not provide access to these files.

### Input specification

| Input CSV (legacy filename) | Required fields |
| --- | --- |
| `compiled_cn_survey_data.csv` | `outcome_type`, `tobacco_use`, `category`, `subcategory`, `raw_string` |
| `cn_tob_data_2023-09-27.csv` | `sample_size`, `mean_percentage` |
| `cn_data_current_use_ggplot_ready.csv` | `demographic`, `sub_demo`, `indicator`, `prevalance`, `year` |
| `Compiled_OK_Department_Health_Data_2023-09-15.csv` | `Indicator Count Value`, `Indicator Rate Value` |
| `YRBS_OK_2019_2021_2023-09-17.csv` | `ai_an_sample_size`, `ai_an_proportion` |

Additional source columns are retained in the summary tables. Percentages must be on a 0–100 scale. The current-use input accepts `sex`, `age_group`, and `county` demographic categories and `smoking`, `ecig`, and `smokeless` product indicators. The input field `prevalance` retains its legacy spelling for compatibility.

### Run with authorized data

1. Use a separate, private local copy of `analysis.R`.
2. Configure two existing, secure directories outside any Git working tree using the R Console:

   ```r
   Sys.setenv(CN_DATA_DIR = "C:/path/to/authorized-inputs")
   Sys.setenv(CN_OUTPUT_DIR = "C:/path/to/secure-outputs")
   ```

3. In the private copy of the script, set `USE_SYNTHETIC_DATA <- FALSE` and click **Source**.
4. Review the generated outputs locally. Do not commit the private configuration, input data, or derived results. Restore synthetic mode when finished.

The script requires separate input and output directories for restricted runs and rejects locations inside a Git working tree or the public release directory.

## Data governance and interpretation

This code-only release respects the confidentiality of the original collaboration. It contains no original data, derived survey estimates, internal report materials, or actual result figures. Synthetic geographic labels represent demonstration groups rather than actual communities.

Synthetic results are suitable for demonstrating the workflow, testing, and training only. They must not be interpreted as estimates for Cherokee Nation, American Indian or Alaska Native populations, or any other real population.

Access to restricted data and any use or distribution of derived results remain subject to the applicable data-use authorization and Cherokee Nation data-governance requirements. This independent code demonstration is not an official report or an endorsement by Cherokee Nation.

**Developed by Hayden Hedman for the 2023 tobacco-use epidemiology project.**
