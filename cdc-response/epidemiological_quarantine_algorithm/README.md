# Triage and Decision Support Engine

A synthetic demonstration of an intake and quarantine decision workflow based on an algorithm developed during a CDC emergency response. It combines transparent rules with a classifier trained to reproduce rule-generated labels.

## Approach

- Generate synthetic arrivals, symptoms, and facility census records.
- Apply pathogen- and symptom-based rules to produce triage decisions and reasons.
- Train and evaluate a random forest against the rule-generated labels, then summarize outputs.

## Data and outputs

The public examples are synthetic. The ML task measures agreement with the rules, not independent clinical validity or improved patient outcomes. The example rules are historical demonstrations, not current clinical guidance.

## Code

Run from this project folder with Python and the packages imported by the scripts:

```bash
python data_generator.py
python triage_engine.py
python symptoms_ml_predictor.py
```

Generated inputs are written to `input/` and reports to `output/`. The rules use the current date, so generated outputs can change over time. Review dependencies and inputs before running; a pinned environment is not provided.
