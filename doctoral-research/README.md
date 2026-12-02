# Doctoral Research: Spatial and Longitudinal Risk

A research program examining antimicrobial resistance across linked human, animal, and environmental systems in rural Ecuador. The work combines field study design, longitudinal data, statistical modeling, spatial analysis, and peer-reviewed publication.

## Problem

How do small-scale poultry production and animal movement relate to resistance patterns in nearby households and animals? The studies bring together repeated sampling, laboratory results, spatial exposure, and community context to investigate that question.

## Approach

- Analyze repeated resistance measurements across sampling periods using generalized linear mixed-effects models.
- Investigate spatial relationships between poultry production, household location, and animal movement.
- Connect quantitative results with community perspectives on changing production practices.

Hayden Hedman is first author of the studies linked below. The research was conducted with multidisciplinary collaborators; individual contributions are documented in the papers.

## Selected findings

- Across three sampling periods, resistance increased for 6 of 12 antibiotics in children and 4 of 12 in backyard chickens between the first two periods. These are observational associations, not proof of a causal pathway. [Study](https://pubmed.ncbi.nlm.nih.gov/31788532/).
- A spatial study did not find a statistically significant relationship between household distance to small-scale farming and resistant *E. coli* in chicken or human samples. [Study](https://pubmed.ncbi.nlm.nih.gov/32876005/).
- A separate study reported high cefotaxime resistance in farmed broilers and shared resistance-gene sequences in human and chicken isolates, suggesting a possible spillover pathway. [Study](https://pubmed.ncbi.nlm.nih.gov/30457098/).

## Publications

- [Impacts of small-scale chicken farming activity on antimicrobial-resistant *E. coli* carriage](https://doi.org/10.1016/j.onehlt.2019.100112), *One Health*, 2019.
- [Spatial exposure and free-ranging chicken movement](https://doi.org/10.4269/ajtmh.20-0076), *American Journal of Tropical Medicine and Hygiene*, 2020.
- [CTX-M-producing *E. coli* in small-scale poultry farming](https://pubmed.ncbi.nlm.nih.gov/30457098/), *American Journal of Tropical Medicine and Hygiene*, 2019.
- [“Chicken dumping”: Motivations and perceptions in shifting poultry production practices](https://doi.org/10.1016/j.onehlt.2021.100296), *One Health*, 2021.

## Code and data

- [`amr_epi_mem.r`](amr_epi_mem.r) illustrates mixed-effects modeling with generated data; its results are not the published estimates.
- [`chicken_movement.r`](chicken_movement.r) is a legacy spatial example referencing an external Google Sheet. Data access, coordinate handling, package compatibility, and reproducibility have not been verified.

These scripts are examples, not a complete reproduction of the papers. The original study datasets and full published-analysis pipeline are not provided in this folder. Refer to the papers for study methods and results.
