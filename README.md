# MediLink AI

Health monitoring and clinical decision support for doctors (Fundamentals of AI semester project, Air University).

> **Decision support for clinicians, not a diagnosis.** This project uses only synthetic patients and
> public, anonymous training data. It is not a medical device.

MediLink AI works at three time scales:

1. **Consultation:** symptoms in English or Roman Urdu, a three-state neural net, conformal prediction
   sets (with "refer" when unsure), next question by information gain, rule-based triage, and treatment
   options filtered by a constraint solver.
2. **Patient:** NEWS2 at each visit, trends across visits, and deterioration alerts.
3. **Population:** anonymous counts from clinics, CDC EARS C1/C2/C3 outbreak detection, and district
   prior shifts.

It also includes federated averaging across clinics, doctor feedback logging, drift monitoring and a
model registry.

## Dataset

The model is trained on the Kaggle "Disease Symptom Prediction" dataset by itachi9604 (Pranay Patil):
https://www.kaggle.com/datasets/itachi9604/disease-symptom-description-dataset

The raw files are not in this repository. Download them and place these four files in `data\raw\`:
`dataset.csv`, `Symptom-severity.csv`, `symptom_Description.csv`, `symptom_precaution.csv`.

The diabetes or prediabetes risk screen uses the cleaned CDC Diabetes Health Indicators survey (BRFSS 2015, US data,
same source as UCI id 891): https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset
Place `diabetes_binary_health_indicators_BRFSS2015.csv` in `data\raw\`.

## Installation (Windows, Python 3.12)

```
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -r requirements-train.txt
```

## Rebuild the data splits

The splits in `data\processed\` are generated files and are not in git. Rebuild them from the raw files
(the split uses a fixed seed, so the result is the same every time):

```
.venv\Scripts\python -m ai.data_prep
```

## Tests

```
.venv\Scripts\python -m pytest -q --tb=short
```

## Models and evaluation

```
.venv\Scripts\python -m ai.baselines       # baseline classifiers (eval\baselines.csv)
.venv\Scripts\python -m ai.tristate_net    # three-state network (eval\tristate.csv)
.venv\Scripts\python -m ai.export          # runtime artifacts (artifacts\)
.venv\Scripts\python -m ai.coverage        # conformal coverage and set size (eval\conformal.csv)
.venv\Scripts\python -m ai.chronic_risk    # diabetes or prediabetes risk (screening only) (eval\diabetes_risk.csv)
.venv\Scripts\python -m ai.population.evaluate   # outbreak detection on simulated data (eval\ears.csv)
.venv\Scripts\python -m ai.federated       # recipe search, then central vs federated vs local only (eval\federated*.csv), about 2 h on 2 CPU workers
.venv\Scripts\python -m ai.drift           # drift monitor on simulated case streams (eval\drift.csv)
.venv\Scripts\python -m ai.evaluate smoke # quick bug check on val (2 epochs, 50 patients, writes only to logs\)
.venv\Scripts\python -m ai.evaluate       # final evaluation on the test split (split seed 42); writes eval	est_used.json and refuses to run twice
```

The federated model is recorded in `artifacts\registry.json` as a candidate only. Promotion
(`ai.registry.promote`) needs a named human approver and refuses a candidate that is worse than the live
model on val top-3 accuracy or conformal coverage.

## Demo app

```
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\streamlit run app.py
```

The app runs the exported model and the reasoning modules directly (no PyTorch needed) on synthetic and simulated data.
