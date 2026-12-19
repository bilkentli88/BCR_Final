# Budgeted retrieval

A retrieval service can update a changed record once or spend the same
budget verifying answers as requests arrive. This repository evaluates
how demand forecasts affect that choice.

## Reproduce the results

Use Python 3.12 in a clean virtual environment. From the repository root run

```sh
python -m pip install -r requirements.txt
python reproduce.py
```

The runner copies the analysis inputs to a new directory named
`output`, runs the simulations and checks the generated tables against
the 16 reference tables in `results`. Move or rename an existing output
directory before rerunning. The standard run uses cached model outputs
and needs no GPU or remote service after installation.

## Analyses

| Directory | Purpose |
| --- | --- |
| data/controlled | Demand and action data for the controlled workloads |
| data/wikimedia | Transition records, view counts, request order, action outcomes and timings |
| controlled | Compare adaptive and fixed update counts under a common ranking |
| variable | Vary the strength of a binary demand signal |
| stochastic | Compare demand scenarios with point forecasts |
| transfer | Test shifts in demand, prices and budgets |
| wikimedia | Replay observed changes under simulated request workloads |
| fields | Check extracted fields and repair answers against the source records |
| panel | Evaluate cached lexical and neural answers for country indicators |
| sensitivity | Compare allocation rules under alternative costs and success criteria |
| precision | Check weighting, timing of training labels and statistical precision |

Run `python check_theory.py` for the small finite-support checks alone.
Each reference filename starts with its analysis directory. For example,
`results/transfer_results.csv` corresponds to `output/transfer/results.csv`.

## Interpretation

Current grounded success (CGS) is the fraction of requests answered
correctly using current evidence. Some simulations allow limited success
from stale state as a proxy. The strict sensitivity sets this credit to
zero. Scores are fractions unless a column specifies percent or percentage
points. Policy differences use the first named policy minus the second.

Wikimedia requests are constructed from pageviews. The held-out and later
samples contain 58 and 109 transitions respectively. The arrival files
preserve request order and the held-out file includes the fixed binary
repair and stale draws. The later sample uses measured event outcomes.
The field checks measure agreement with recorded values and operations.
They do not establish human judgments of semantic correctness.

The panel uses measured country indicators, templated questions and
simulated arrivals. Its primary comparison gives equal weight to each
workload. The pooled sensitivity gives each request equal weight.
Bootstrap intervals are conditional on the fitted policies and observed
samples.

## Scope

The analysis starts from the supplied observations and model outputs.
It does not fetch source revisions, repeat hardware profiling or retrain
language models. For optional new panel inference, use a separate copy
of the panel directory and run `python evaluate.py` or
`python evaluate.py --neural` there. The neural path requires PyTorch,
Transformers, Hugging Face Hub and access to model weights. It resolves
model versions at runtime and replaces the corresponding output files.
The environment files identify the models used for the supplied results.

See DATA_NOTICE.md for data sources and reuse terms.
