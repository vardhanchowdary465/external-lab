# DoW Guard: defensive prototype

DoW Guard is a small, dependency-free demonstration of cloud Denial-of-Wallet
detection. It can classify either synthetic telemetry or a preprocessed,
labeled dataset. It does not send requests, connect to a cloud account, block
addresses, or change infrastructure.

## Included

- Simulated telemetry from five independent clients.
- Federated logistic regression using local gradient updates and FedAvg. The
  coordinator aggregates model weights, not the clients' sample records.
- Adaptive mongoose-inspired population search to tune the alert threshold on
  a separate validation set.
- A held-out evaluation with accuracy, precision, recall, and F1.
- Per-alert feature explanations and mitigation recommendations.
- Dataset mode with source-ID-separated train, validation, and test splits.
- Optional federated multi-class attack-type classification when ground-truth
  attack labels are present.

The optimizer is an educational mongoose-inspired threshold search, not a
claim of reproducing a specific published Adaptive Mongoose Optimization
variant. The feature contribution explanations are model-level signals, not
causal proof that a source is malicious. Treat alerts as review candidates.
The supplied reference paper describes binary bot/normal detection using
z-score normalization, HHO feature selection, a GRU/TCN/CAE ensemble, and MMPA
tuning. This project does not reproduce that neural architecture or claim its
reported accuracy; its detector remains federated logistic regression.

## Run

Requires Python 3.10 or later; there are no third-party packages.

```powershell
python -m dow_guard
```

Useful options:

```powershell
python -m dow_guard --seed 23 --samples-per-client 200 --alerts 5
```

The default output is a readable classification report. Add `--format json`
for structured JSON or `--format simple` for a boxed status/reason/cost/type
summary. If actual USD costs are present, pass `--usd-inr-rate <rate>` to also
show an INR conversion; the rate is supplied by the user and is not fetched
automatically. Source IDs in the synthetic demo are fabricated.

Run classification on the preprocessed dataset:

```powershell
python -m dow_guard --dataset "dataset_preprocessed.csv" --alerts 10
```

Use the compact report format with:

```powershell
python -m dow_guard --dataset "dataset_preprocessed.csv" --format simple
```

With actual `cost_usd` values and a user-provided conversion rate:

```powershell
python -m dow_guard --dataset "dataset_preprocessed.csv" --format simple --usd-inr-rate 86
```

The report states whether an attack was detected, the inferred attack type,
the cost summary, and the strongest model explanation. Without an actual
`cost_usd` field, cost remains a normalized risk proxy, not a currency amount.
When that field is present, the report sums supplied USD charges for flagged
rows; that amount is not necessarily incremental cost caused by an attack.

The dataset's `bot=True` label is treated as the positive (bot/attack) class.
Dataset evaluation holds out entire `source_id` groups to reduce source
leakage; the validation split is used to tune the alert threshold. Explanations
show each feature's additive contribution to the logistic model's bot log-odds.
They explain the model score, not the cause of an event. When ground-truth
attack types are supplied, type explanations compare additive feature
contributions to the predicted class logit against the strongest competing
class. These are model signals, not causal proof. Review the dataset's label
semantics before interpreting bots as malicious attacks. Without attack-type labels, the report uses an unvalidated heuristic score
baseline: burst-like scores use normalized peak CPU and active-function counts;
continual-inconspicuous proxy scores use average CPU relative to peak CPU; and
background-chained proxy scores use background-trigger categories and latency.
These scores are not calibrated probabilities and do not implement Gringotts,
DoWNet, FaaSMT, FODWNN-DoWAD, Random Forest, or SVM. The bundled telemetry has no
request sequences or function-call chains, so these attack types cannot be
verified; ambiguous or unsupported signals remain unclassified.
The reference paper also does not define those subtype labels or a monetary
cost formula. Use ground-truth `attack_type` labels for supervised subtype
classification and actual per-row `cost_usd` values for billed-cost totals.
Without them, subtype output is heuristic and cost output is a relative-risk
proxy, not a USD estimate.

For supervised multi-class attack-type detection, add an `attack_type` column
to the raw input CSV. Every `bot=True` row must have a ground-truth label:
`Blast DoW`, `Continual Inconspicuous DoW`, or `Background Chained DoW`.
Non-bot rows are assigned `normal`. Preprocessing preserves the labels, and
dataset mode trains a separate federated softmax classifier on attack samples.
Each source-level train, validation, and test split must contain all three
classes, with at least three distinct source IDs per class. Add `cost_usd` only
when each row has an actual non-negative USD charge. The existing binary bot
detector remains available when labels are absent. The bundled CSVs contain
only binary bot labels and no actual-dollar field, so their types remain
heuristic and their cost remains a relative proxy.
Synthetic mode marks its type as simulated.

## Tests

```powershell
python -m unittest discover -s tests -v
```

## Preprocessing a CSV dataset

The dataset preprocessor uses only measurements present in the input CSV. It
min-max normalizes numeric columns, one-hot encodes `FunctionId`,
`functionTrigger`, and `vmcategory`, maps `bot` to a binary label, and encodes
time-of-day from `timestamp`. It omits the row `Id`, raw `IP`, and unsupported
error, cost, and cache-miss features. Optional `attack_type` and `cost_usd`
columns are preserved as ground-truth labels and per-row USD charges; costs
are not normalized. Non-bot rows are labeled `normal`. Raw IP values are
replaced with file-local pseudonymous source IDs.

```powershell
python -m dow_guard.preprocessing "C:\Users\renuk\OneDrive\Desktop\dataset.csv" "dataset_preprocessed.csv"
```

The output contains normalized features, `label`, and `source_id`, plus
`attack_type` and/or `cost_usd` when supplied in the source CSV. Load the
preprocessed file with its inferred feature schema:

```python
from dow_guard.preprocessing import load_preprocessed_dataset

samples = load_preprocessed_dataset("dataset_preprocessed.csv")
```

For other CSVs, `load_samples_from_csv` still expects the six normalized
features used by the synthetic demo unless an explicit `feature_names`
sequence is provided. The default demo continues to use synthetic data.

Before using real telemetry, ensure the dataset is authorized and
privacy-reviewed. Add authentication, audit logging, human approval, and
provider-specific safeguards before integrating enforcement or cloud billing
controls. This demo deliberately leaves enforcement manual.
