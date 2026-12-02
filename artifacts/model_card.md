# Model card: MediLink AI symptom model, version 1.0.0

## Intended use
Decision support for clinicians in primary care. It lists the diseases a symptom picture is compatible with, asks
the next most useful question, and says "refer" when it is unsure. It never gives a diagnosis, a dose or a
treatment on its own: emergencies come from rules and NEWS2, treatments from the constraint solver, medicine
limits from `kb/medications.json`. Users: doctors and clinic staff who can overrule every output.

## Model
Three-state symptom vector (present +1, said no -1, unknown 0, 131 symptoms), MLP 131-128-64-41, ReLU,
dropout 0.3, Adam, early stopping, temperature scaling (T = 0.815), split conformal prediction sets (alpha 0.1,
Mondrian groups by number of known symptoms; an empty set means refer). Forward pass in numpy from `model.json`.

## Data
Public Kaggle symptom set (4,920 rows, 304 unique after deduplication, 41 diseases, 131 symptoms). Stratified
split 55/10/15/20 (train, val, calib, test). Training hides 0 to 70% of present symptoms and marks 0 to 10 absent
ones as "said no", freshly every epoch. Calibration and test use 10 seeded masked copies per patient per hidden
level (0, 25, 50, 75%).

## Test results (split seed 42, test split used once; 61 patients, 610 copies per level)
| hidden | top 1 | top 3 | macro F1 | ECE (T-scaled) |
|---|---|---|---|---|
| 0% | 0.998 | 1.000 | 0.998 | 0.005 |
| 25% | 0.989 | 0.998 | 0.985 | 0.020 |
| 50% | 0.893 | 0.982 | 0.877 | 0.032 |
| 75% | 0.577 | 0.839 | 0.559 | 0.090 |

Best baseline at 50% hidden: Naive Bayes, top 3 0.997 (top 1 0.944). The net is 1.5 points lower in top 3, so it
stays the main model under the 2 point rule, with Naive Bayes as the tested alternative. Conformal coverage at
alpha 0.1 on test: 0.902 overall; 0.998, 0.997, 0.943 and 0.670 at 0, 25, 50 and 75% hidden. Average set size
1.14, refer rate 0.6%. Temperature scaling lowers ECE at 50% hidden from 0.069 to 0.032.

The final test is a single split seed because of time. The validation results over split seeds 42 to 46 in
`eval/` show the spread between splits. Provisional validation numbers from earlier steps are superseded by the
test numbers here where they differ.

## Limits and known failure cases
- Conformal coverage falls to 0.670 at 75% hidden on test (also 0.670 on val), far under the 0.90 target: with
  few symptoms known the set can be wrong. The app must show the low-evidence warning.
- The symptom data is a clean public Kaggle set, not real clinic records. Real accuracy will be lower than reported.
- Unknown diseases: a model that never saw 5 diseases flagged only 22.5% of their cases (refer or a set of 3 or
  more), 11% with no symptom hidden. It is not a reliable detector of new diseases.
- Questions: the information gain engine stops earlier but is less accurate at the stop than asking the most
  common symptoms first (top 3 0.59 against 0.81 from one starting symptom). "No" answers chosen by the engine
  lowered the accuracy of this net, which was trained on random "no" answers (`eval/e8_said_no.csv`).
- The demo app differs from the evaluated engine: it keeps "no" answers out of the model's input and asks at least 5 questions. This was checked on validation only (split seed 42, `eval/app_policy_val.csv`): top 3 at the stop 0.84 against 0.62, but conformal coverage there was only 0.77 (nominal 0.90). These are not test numbers.
- The daily maximum is unverified for 28 of 50 medicines in `kb/medications.json`; those are shown as unverified.
- The diabetes or prediabetes risk model is trained on US survey data (BRFSS 2015) with a self-reported label,
  PPV about 0.29, and is not validated for Pakistan. Screening only.
- Pregnancy blood pressure rules rest on secondary sources (ACOG Practice Bulletin 222 and the ISH 2020
  originals were not fetched).
- Drift monitoring still gives false alerts on 2 of 5 stable streams with 10% wrong doctor labels.
- Federated updates use clipping and noise but carry no formal privacy guarantee.
- Outbreaks are simulated and step shaped, so real detection will be slower than reported.
- Decision support only, never a diagnosis.
- Triage rule combinations and treatment tables need clinical review before real use.
- The final test is a single split seed.
