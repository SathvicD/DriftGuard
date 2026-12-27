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

The report includes a 1-row final window; its distances are unstable and should not be interpreted as drift. Fixed-size windows can split equal timestamps, and the short New Year sample and time-of-day effects limit interpretation. The test split is not used. Synthetic tests cover ordering, partial windows and invalid inputs, but not a live pipeline.

Run `python -m src.impact_simulator.validation_windows` after training the provisional model to write reports/validation_window_errors.csv. It adds MAE and RMSE to the descriptive replay windows using observed validation fares. Labels are required; this is offline evaluation, not a live impact simulator or a causal estimate. The final one-row window is unstable. The short, biased sample and post-trip features limit interpretation; the test split remains untouched.

After running the replay, `python -m src.fingerprint_memory.compare_windows` writes reports/validation_nearest_prior.csv. It compares each eligible window's six KS/TV magnitudes to earlier eligible windows from the same replay using equal-weight RMS distance. The CLI excludes windows with fewer than 5,000 rows; the first eligible window has no match. Similar magnitudes can hide different directions or categories: nearest does not mean recurrence or causation. This is an offline exploratory comparison, not operational fingerprint memory, alerting, or a validated matching rule.

## Local validation dashboard

From the project root, run `python backend/server.py` and open http://127.0.0.1:8000. Stop the server with Ctrl+C. The server uses only the Python standard library and binds to localhost.

The dashboard reads `reports/validation_replay.csv`, `reports/validation_window_errors.csv`, and `reports/validation_nearest_prior.csv` on each request. Generate those reports using the commands above before starting; use Refresh reports after regenerating them.

Missing files are reported in the interface. This is a read-only, offline validation explorer, not a live monitoring system. It does not ingest a stream, trigger alerts, retrain, or perform recovery. The sample and model limitations above still apply; the final one-row window is unstable and should not be interpreted as drift.
