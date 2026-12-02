# Reinforcement Learning for Simulated Resistance Dynamics

A simulation study comparing adaptive and baseline policies for copper exposure in a simplified microbial environment. [Read the preprint](https://www.biorxiv.org/content/10.64898/2025.12.18.695270v2).

## Approach

A custom environment models growth, exposure, and resistance. A Q-learning agent is compared with random and rule-based policies across experimental conditions. Additional scripts support diagnostics, sensitivity analysis, tables, and figures.

## Data and outputs

The environment is simulated and its exposure assumptions are informed by [Li et al. (2021)](https://doi.org/10.1186/s13568-020-01173-6). Results describe the model under its assumptions; they do not establish clinical effectiveness or biological outcomes in real populations.

## Code

- [`src/copper_resistance_env.py`](src/copper_resistance_env.py): environment.
- [`src/copper_q_learning_agent.py`](src/copper_q_learning_agent.py): Q-learning policy.
- [`src/run_experiments.py`](src/run_experiments.py): experiments across agents and conditions.
- Other scripts in [`src/`](src/) generate diagnostics, sensitivity analyses, tables, and plots.

Review script configuration and dependencies before running; a pinned environment is not provided. Consult the preprint for the study design and results.
