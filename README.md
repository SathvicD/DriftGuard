# DriftGuard - provisional setup

This workspace contains data preparation, an exploratory model and offline replay, and a local read-only dashboard. It is not a finished live drift monitoring system.

## Data and reports
The raw NYC Open Data 2025 Yellow Taxi query is in data/raw. It covers pickup times from Jan 1 00:00 through Jan 3 00:00, 2025 inclusive. This period is provisional.

src/audit_data.py creates reports/raw_data_audit.txt. src/prepare_taxi.py creates the 100,000-row data/processed/taxi_provisional.csv and reports/preparation.txt. src/eda_taxi.py creates training-only reports/eda_train.txt and eda_train.png.

Run from the project root with the selected venv interpreter, in order: python src/audit_data.py, python src/prepare_taxi.py, then python src/eda_taxi.py. These scripts overwrite their generated outputs.

## Limitations and remaining work
The short New Year sample has no weekend trips and cannot establish long-term drift. Missing passenger counts were excluded, which may bias the sample; extreme positive values remain. See preparation.txt before modeling.

Define the prediction point and final dataset period before modeling: trip distance and drop-off location may not be known at pickup. Online drift detection, streaming, alerting and recovery remain unimplemented. The local dashboard is read-only. Tests cover synthetic metrics, model behavior and the dashboard API.

Python 3.11 and initial dependencies are present. Windows Application Control blocks PyArrow on this machine; the CSV prototype avoids it. WSL and Docker Engine were verified. Kafka remains unconfigured.

src/baseline_taxi.py generates reports/baseline_validation.txt: a naive training-mean comparator evaluated on validation only. It ignores features and is not a production model; the test split remains untouched.

src/train_taxi.py trains an exploratory Ridge model on the training split and writes reports/ridge_validation.txt and models/taxi_ridge_provisional.joblib. Validation MAE is $3.10 and RMSE $5.44, compared with $12.55 and $18.13 for the mean comparator. It uses actual trip distance and drop-off zone, so it is a post-trip experiment, not a pickup forecast or a deployment-ready model. The test split remains untouched.

src/drift_detection/batch_compare.py compares training and validation distributions using descriptive KS distances for numeric features and total-variation distances for categorical features. It writes reports/batch_distribution_comparison.txt. These are not alerts or evidence of long-term drift: the short New Year sample and time split affect the differences. No thresholds, p-values or causal claims are provided.

Run the synthetic model and metric smoke tests with `python -m unittest discover -s tests -v`. These tests do not validate the full pipeline or production behavior.

Run `python -m src.streaming.replay` from the project root for an offline validation replay. It sorts validation by pickup time, compares consecutive 5,000-row windows to the training reference, and writes reports/validation_replay.csv. This is not Kafka, live streaming, alerting or production monitoring.

The committed validation reports contain three eligible windows (5,001, 5,000, and 5,000 rows), preserving all 15,001 validation records. Replay keeps equal timestamps together and merges an undersized final window into its predecessor; actual sizes may exceed 5,000. A sole undersized window is retained with eligible=False and must not trigger an alert. The short New Year sample and time-of-day effects still limit interpretation. The test split is not used. Synthetic tests cover ordering, partial windows and invalid inputs, but not a live pipeline.

Run `python -m src.impact_simulator.validation_windows` after training the provisional model to write reports/validation_window_errors.csv. It adds MAE and RMSE to the descriptive replay windows using observed validation fares. Labels are required; this is offline evaluation, not a live impact simulator or a causal estimate. The committed error report uses the same timestamp-aware window boundaries. The short, biased sample and post-trip features limit interpretation; the test split remains untouched.

After running the replay, `python -m src.fingerprint_memory.compare_windows` writes reports/validation_nearest_prior.csv. It compares each eligible window's six KS/TV magnitudes to earlier eligible windows from the same replay using equal-weight RMS distance. The CLI excludes windows with fewer than 5,000 rows; the first eligible window has no match. Similar magnitudes can hide different directions or categories: nearest does not mean recurrence or causation. This is an offline exploratory comparison, not operational fingerprint memory, alerting, or a validated matching rule.

## Local validation dashboard

From the project root, run `python backend/server.py` and open http://127.0.0.1:8000. Stop the server with Ctrl+C. The server uses only the Python standard library and binds to localhost.

The dashboard reads `reports/validation_replay.csv`, `reports/validation_window_errors.csv`, and `reports/validation_nearest_prior.csv` on each request. Generate those reports using the commands above before starting; use Refresh reports after regenerating them.

Missing or inconsistent files are reported in the interface. The API checks window IDs, counts, time boundaries, eligibility, metric values and nearest-prior consistency before returning reports. This does not prove model/reference identity when reports have identical boundaries and metrics; a shared run ID and atomic snapshots remain future work. This is a read-only, offline validation explorer, not a live monitoring system. It does not ingest a stream, trigger alerts, retrain, or perform recovery. The sample and model limitations above still apply; regenerate all three CSV reports together.


## Controlled synthetic drift benchmark

Run from the project root:

```bash
python -m src.drift_detection.experiment
python -m unittest discover -s tests -v
```

The benchmark generates independent taxi-like training, reference, calibration and evaluation samples. It fits a disposable Ridge model in memory; it does **not** read or overwrite the original CSVs, model or validation reports. The default seed is 42. Options: `--seed`, `--window-size`, `--calibration-runs`, `--trials`, `--output`. The committed results under `reports/controlled_drift/` include each trial, summary and metadata (including library versions and thresholds).

Scenarios: normal; distance shift (oversample long trips without replacement); passenger shift (oversample multi-passenger trips); joint shift; concept shift (same inputs as the normal trial, add $8 to its observed target). Covariate shifts keep the original synthetic feature/label pairs; the concept shift changes labels only. The deliberately simple fare relationship is not NYC evidence.

For each feature, an empirical 99th-percentile threshold is established from 100 independent normal calibration samples against a fixed reference. A trial alerts if any KS/TV score strictly exceeds its threshold. This is a synthetic, sample-size-specific benchmark, not a calibrated production detector or a formal multiple-testing guarantee. Evaluation trials are separate from calibration, share the fixed reference, and are paired across scenarios. The reported alert rate is a fraction of 20 trials, not a population estimate. MAE/RMSE use observed labels; no label-free impact estimate is claimed. Input-only monitoring cannot detect a pure concept shift. Future work must validate thresholds on a representative real reference and develop delayed-label performance monitoring. Covariate scenarios now reject full-pool draws, constant targets, and draws that fail to increase the targeted feature prevalence relative to the pool. This validation may reject a small or weak random draw rather than report it as known drift.

### Supplementary robustness study

Run `python -m src.drift_detection.robustness` to reproduce `reports/drift_robustness/`. It preserves the original benchmark and adds three seeds (42–44), relative oversampling weights 2, 4 and 8, and a pickup-location shift. The committed 540 trial rows include 360 covariate-shift evaluations (all alerted), but normal windows alerted in 3 of 30 trials at each weight, illustrating finite-sample calibration uncertainty. Normal and concept windows repeat across weights by design, and the concept alerts are exactly the normal alerts, not detection of the label change. Weights describe the sampling mechanism, not universal severity levels. A second independent set of normal calibration windows calibrates the 95th percentile of the maximum normalized feature distance (joint alert threshold). The empirical cutoff is specific to the synthetic distribution and sample size, not a production guarantee. Results include per-trial scores, metadata and descriptive Wilson intervals; shared references and paired runs mean the intervals are not formal independent-sample guarantees. The study still monitors marginal features, not changes in their dependence structure, and label-only shifts may remain invisible.

GitHub Actions runs the unittest suite and original benchmark on Python 3.11 using the pinned requirements. The benchmark writes to a temporary runner directory, not the repository artifacts.

To update the existing offline dashboard locally, run these together after installing the project's compatible dependencies and ensuring its original dataset and locally trusted model are available:

```bash
python -m src.streaming.replay
python -m src.impact_simulator.validation_windows
python -m src.fingerprint_memory.compare_windows
```

The committed validation reports already use these boundaries. The fixed replay uses a target/minimum of 5,000 by default; explicit `min_window_size` allows smaller partial windows for experiments. An entire undersized window is retained, clearly marked ineligible and filtered from fingerprint matching. Existing analysis remains post-trip and offline.
