# Healthify: Interactive Influenza Analytics

A collection of interactive applications for exploring influenza hospitalization data and epidemiological scenarios. [Open the live site](https://h-hedman.github.io/healthcare-data-science/healthify-flu-app/).

The project began as a Georgia Tech health informatics practicum pilot led by Hayden Hedman and was later extended for population health research.

## Approach

Healthify combines data preparation, interactive visualization, and modeling. Five R Shiny apps cover geographic patterns, synthetic clinical-text exploration, epidemic simulation, social vulnerability scenarios, and vaccination scenarios. The static site also presents demographic and longitudinal summaries.

## Data and outputs

The project uses public [CDC FluSurv-NET data](https://gis.cdc.gov/GRASP/Fluview/FluHospRates.html) and illustrative inputs. The NLP example uses synthetic clinical notes. Simulation results depend on model assumptions and are not clinical forecasts.

GitHub Pages serves the static site; Posit Connect Cloud hosts the five interactive apps. The [deployment guide](deployment/README.md) records app destinations and publishing steps.

## Run locally

From this folder, install the required R packages and run an app:

```r
install.packages(c("shiny", "ggplot2", "deSolve", "viridis", "reshape2",
                   "incidence", "plotly", "dplyr", "maps", "readr",
                   "tidyverse", "lubridate", "tidytext", "quanteda",
                   "ggwordcloud", "rsconnect"))
source("scripts/project-library.R")
shiny::runApp("apps/app_sir")
```

Each app has an entry point in `apps/<app_name>/app.R`. The geographic app accepts `final_processed_data/geographic_incidence_data.csv`; the NLP app accepts `final_processed_data/medical_notes_flu_symptom_nlp.txt`.

Before publishing app changes, run `source("scripts/check-apps.R")` and follow the [deployment guide](deployment/README.md). A Git push updates the static site source but does not redeploy the Shiny apps.

## Use

This project is for educational and demonstration purposes. Cite CDC data and other sources appropriately when reusing the work.
