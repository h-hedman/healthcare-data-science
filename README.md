# Healthcare Data Science

Applied data science, machine learning, and decision tools for complex health and population data. This portfolio brings together longitudinal research, simulation, surveillance analytics, and operational systems.

## Featured work

| Project | Problem and approach | Methods and outputs |
| --- | --- | --- |
| [Doctoral research: spatial and longitudinal risk](doctoral-research/) | Investigated resistance patterns across human, animal, and environmental systems in rural Ecuador. | Mixed-effects and spatial analysis; first-author peer-reviewed studies and illustrative R code. |
| [Healthify: interactive analytics](healthify-flu-app/) | Built an interactive site for exploring influenza hospitalization data. | R, Shiny, visualization, forecasting and simulation. [Open the site](https://h-hedman.github.io/healthcare-data-science/healthify-flu-app/). |
| [FluSurv-NET: longitudinal surveillance](surveillance-analytics/fluserv-net-surveillance/) | Analyzed 16 influenza seasons across pre-pandemic, pandemic, and recovery periods. | Python, regression, seasonal decomposition, forecasting and anomaly detection. [Preprint](https://www.medrxiv.org/content/10.64898/2026.03.15.26348430v1). |
| [Emergency response: reporting and triage](cdc-response/) | Translate surveillance data into reports and consistent intake decisions under field constraints. | R, Shiny, Python, rule-based decision support and synthetic demonstrations. |

## More projects

- [Research modeling](research-modeling/): reinforcement learning, classification, simulated longitudinal intervention analysis, and logistic regression.
- [Summit County Public Health](scph/): public-facing dashboards and local surveillance products.

## Repository guide

| Folder | Contents |
| --- | --- |
| [doctoral-research/](doctoral-research/) | Published One Health research and illustrative analysis scripts |
| [cdc-response/](cdc-response/) | Emergency response reporting and triage demonstrations |
| [surveillance-analytics/](surveillance-analytics/) | Longitudinal influenza surveillance analysis |
| [research-modeling/](research-modeling/) | Applied ML, simulation and statistical modeling projects |
| [healthify-flu-app/](healthify-flu-app/) | Static Healthify site and source for five Shiny apps |
| [scph/](scph/) | Summit County public health projects |

Projects document their data sources, methods, and limitations individually. Synthetic demonstrations are identified as such; published research findings are linked to their original studies. Project code and data availability vary.

## Working with the repository

Clone this repository and work from the relevant project folder. Consult each project README for inputs and dependencies. Healthify's static site is published from its existing `healthify-flu-app/` path; the interactive apps run separately on Posit Connect Cloud. See the [deployment guide](healthify-flu-app/deployment/README.md) for app maintenance.

Healthify and SCPH are ordinary project folders, not nested repositories. Their earlier histories were imported into this repository.
