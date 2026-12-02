# Simulated Intervention: Longitudinal Impact Analysis

A synthetic panel-data demonstration of fixed effects and staggered intervention timing in a diabetes setting.

## Approach

Simulate patient-level monthly outcomes and treatment timing, then fit fixed-effects and event-study specifications. The plots show the generated outcome trajectories and estimated effects across relative time.

## Data and outputs

The simulated cohort contains 7,528 patients over 12 years. Results describe the synthetic data-generation process, not a measured clinical effect. A non-significant pre-trend test alone does not establish parallel trends, and staggered treatment designs require careful estimator and assumption checks.

![Simulated event study](figures/event_study_a1c.png)

## Code

The numbered notebooks in [`notebooks/`](notebooks/) generate the data, prepare the panel, and perform the event-study analysis. The [`figures/`](figures/) folder contains example outputs. Review notebook paths and dependencies before running; a pinned environment is not provided.
