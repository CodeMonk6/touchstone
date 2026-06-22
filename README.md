# Touchstone

**An open, integrity-audited referee _and_ calibrated predictor for Alzheimer's drug-target hypotheses.**

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-pure--numpy%20core-013243?logo=numpy&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-scientific%20computing-8CAAE6?logo=scipy&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-data-150458?logo=pandas&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-GNN%20%2F%20embeddings-EE4C2C?logo=pytorch&logoColor=white)
![Transformers](https://img.shields.io/badge/Transformers-PubMedBERT-FFD21E?logo=huggingface&logoColor=black)
![LLM](https://img.shields.io/badge/LLM-open--weight%20pipelines-412991)
![DuckDB](https://img.shields.io/badge/DuckDB-analytics-FFF000?logo=duckdb&logoColor=black)
![HPC](https://img.shields.io/badge/HPC-SLURM%20cluster-326CE5)
![License](https://img.shields.io/badge/Code-Apache--2.0-green)
![Data](https://img.shields.io/badge/Data-CC--BY--4.0-blue)

---

## What it does

Modern AI overproduces drug-target ideas. In Alzheimer's disease — where roughly 99% of programs
fail — the binding constraint is not _generating_ hypotheses but cheaply _killing_ the bad ones early.

Touchstone is the downstream **referee**. Given a `(target, indication)` or a clinical drug-program
hypothesis, it returns a **temporally validated, integrity-audited, calibrated** verdict —
**kill / advance / abstain** — together with the receipts that justify it.

The guiding discipline is _verifier-first_: **a result that cannot be scored integrity-clean is not a
result.** The measuring instrument — a dependency-free integrity-audit harness — is built before any
model is trained, so every reported number passes the same leakage firewall.

The project directly targets the selection-bias, leakage, and missing-prospective-validation gaps that
recent surveys name as the field's core weaknesses, and ships the trustworthy open layer the field lacks:

- a published **leakage / temporal-validation standard**,
- a **calibrated, abstaining predictor**,
- an **integrity-audited temporal benchmark** (TouchstoneAD),
- an open **negative-knowledge base** (the "graveyard" of failed targets and trials),
- receipted **kill-dossiers**, and
- a git-registered, timestamped **prospective watchlist** of forward calls made _before_ outcomes are known.

## How it works

The system is built as layers, instrument first, so trust is structural rather than asserted.

```
                       ClinicalTrials.gov (AACT)      public genetics / KG sources
                                 |                              |
                                 v                              v
                    dated phase-history reconstruction   entity mapping + KG features
                                 |                              |
                                 +-------------- as-of-T -------+
                                                |
                              leak-safe, time-disjoint labels + features
                                                |
                       +------------------------+------------------------+
                       v                                                 v
            INTEGRITY-AUDIT HARNESS                           FEATURE BLOCKS
   temporal split | metrics | isotonic calibration     trial-design | eligibility text
   conformal abstention | leakage audit | scorer        molecule | frozen embeddings | KG
                       |                                                 |
                       +------------------------+------------------------+
                                                v
                                  calibrated predictor (GBM + ablations)
                                                |
                                                v
                            VERDICT  ->  kill / advance / abstain  +  dossier
                                                |
                                                v
                   dependency-free web demo  +  released, checksummed artifacts
```

1. **Reconstruct history honestly.** Phase transitions are rebuilt from the public AACT export with
   dated provenance, so labels are anchored to what was knowable _as of_ a cut-off year — no future
   leakage into the past.
2. **Build the instrument before the model.** The verifier (temporal split, metrics, isotonic
   calibration, conformal abstention, leakage audit, scorer) is pure-numpy and reproduces anywhere,
   with zero ML dependencies.
3. **Predict, then prove it.** A gradient-boosted predictor is trained on time-disjoint folds, then
   forced through a conjunction of integrity checks before any score is allowed to count.
4. **Explain and abstain.** Verdicts come with kill-dossiers; when the model is not confident, conformal
   abstention lets it decline rather than guess.
5. **Serve faithfully.** A dependency-free server reproduces the trained model's outputs to ~1e-16, so
   the live demo is the same math as the paper.
6. **Register the future.** Forward calls on open programs are committed to a checksummed, timestamped
   watchlist, resolvable against a later data dump — prospective validation by construction.

LLM-assisted pipelines (running on open-weight models behind a swappable provider seam) extract and
normalize structured negative-knowledge — failed-target and retraction signals — from literature and
trial text, with a verbatim-span guard and conservative regex fallback so the model can never silently
fabricate an edge.

## The integrity-audit standard

Every reported result passes the conjunction of:

- **no-future-features** — nothing observable only after the label time,
- **label-time-disjoint** temporal splits,
- **entity-scramble** invariance,
- a **label-permutation null**, and
- a **recency-confound probe**.

Any model that legitimately keys on entity identity (e.g. a knowledge source) is reported
`EXEMPT-UNVERIFIED` under a machine-recorded guard rather than allowed a silent pass — so the audit
trail never overstates what was verified.

## Highlights

- **Verifier-first architecture** — the scoring instrument is built and tested on synthetic fixtures
  before any real model exists.
- **Pure-numpy core** — metrics, isotonic calibration, and conformal abstention implemented from
  scratch; no sklearn, no pydantic, fully portable.
- **Calibrated _and_ honest** — well-calibrated probabilities plus a principled abstain option.
- **Exhaustive modality ablations** — every feature family is tested for marginal lift, including the
  field's reported #1 modality, as engineered features _and_ a frozen-encoder embedding.
- **Prospective by design** — git-registered forward forecasts with SHA-256 manifests and timestamps.
- **Fully released artifacts** — benchmark, negative-KB, calibration report, and red-team dossiers, each
  shipping a manifest with checksums, a datasheet, and Croissant metadata. Public data only.
- **Heavy pipelines run on a SLURM HPC cluster**; the lightweight harness and demo reproduce on a laptop.

## Results

All metrics are integrity-audited under the standard above.

| Question | Result |
|---|---|
| What does genetics give for target → indication advancement? | AUPRC **0.490** — genetics is the bar, and it is near-saturated; nothing orthogonal tested beats it. |
| Can a model predict Phase-2 → Phase-3 advancement at the drug-program unit? | **AUROC 0.829** (AUPRC 0.662, _n_ = 6,834), calibrated (ECE 0.015); clears a metadata baseline and a label-permutation null, with the recency confound ruled out. |
| Where does the signal live? | **Trial design carries it.** An exhaustive ablation shows other modalities are largely redundant once trial-design features are present. |
| How good can open data get? | Advancement prediction **plateaus near AUROC 0.83** at this unit — above the HINT baseline (0.645), below systems built on proprietary omics (~0.88). |

The headline contribution is not the top-line number but the _trustworthy open layer_: a leakage
standard, a calibrated abstaining predictor, an integrity-audited benchmark, an open negative-knowledge
base, receipted kill-dossiers, and a prospective watchlist.

## Tech stack

- **Core / ML:** Python 3.11+, NumPy, SciPy, pandas — with metrics, isotonic calibration, and conformal
  prediction implemented in pure numpy for portability and exact reproducibility.
- **Models:** gradient-boosted trees for the predictor; PyTorch / PyTorch Geometric for knowledge-graph
  GNN experiments; Hugging Face Transformers (PubMedBERT) for frozen text embeddings.
- **LLM pipelines:** open-weight models behind a provider-agnostic interface, with caching, JSON-mode
  structured output, and a verbatim-span guard.
- **Data & analytics:** ClinicalTrials.gov (AACT) export, public genetics / knowledge-graph sources,
  DuckDB / Arrow for analytics.
- **Web demo:** dependency-free — vanilla HTML / CSS / JavaScript front end served by a Python
  standard-library server, serving the trained model faithfully to ~1e-16.
- **Compute:** a SLURM HPC cluster for the heavy build and training jobs.
- **Packaging & provenance:** Apache-2.0 code; CC-BY-4.0 data artifacts with SHA-256 manifests,
  datasheets, and Croissant metadata.

## Status

Active research project. The integrity-audit harness, calibrated predictor, TouchstoneAD benchmarks
(v0 target–indication and v1 trial-level), negative-knowledge base, and the interactive demo are
implemented and reproduce the reported numbers on public data. The 2026 prospective watchlist is
registered and awaiting resolution against a future data release. A full write-up accompanies the
project. This public repository is a showcase; the source remains in a separate private repository.
