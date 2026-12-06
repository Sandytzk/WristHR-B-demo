# WristHR: checking wrist heart rate during movement

This BME6145 Project B checks wrist heart-rate readings during movement. A small neural network assesses PPG features, and fuzzy rules add information from wrist acceleration. The system keeps or flags each reading without changing its value.

The project includes data preparation, five-fold training, and a local demo with figure and data exports. It uses 64,697 overlapping eight-second windows from 15 PPG-DaLiA participants. ECG-derived reference heart rate provides training labels and checks the predictions afterward.

## Run the demo

Open the [online demo](https://wristhr-b-demo.onrender.com) to use the saved five-fold models without starting a local server. The free host may take about a minute to wake after inactivity. For local use, follow the commands below.

Run commands from the extracted project folder containing `train.py`. Use Python 3.10 or 3.11. Create the local environment and install the saved model's dependency versions:

```bash
python3 -m venv ./WristHR_B
./WristHR_B/bin/python -m pip install -r requirements.txt
```

The retained run is `runs/retrain_20261129/`. Start its saved models with:

```bash
./WristHR_B/bin/python demo_app.py \
  --run runs/retrain_20261129 \
  --output demo_exports/retrain_20261129
```

Open <http://127.0.0.1:8765>. In **Window demo**, choose a **Model fold** and a window, then click:

1. **Run analysis** to calculate features and run the saved model.
2. **Enable motion reference** to add the fuzzy-rule risk.
3. **Reveal ECG reference** to check the reading's error.

The left panel selects the test window. The main area shows the four readings, the fuzzy and ECG checks, and the signal plots. Expand **Reading the results** for the metric definitions.

Each fold offers its three test participants. Changing the fold or window clears the previous result. The model weights stay fixed during the demo.

| Display | Meaning |
|---|---|
| **Wrist heart rate** | Heart rate estimated from the current eight-second PPG window, in beats per minute (bpm). |
| **Neural reliability** | The network's score `p`, from 0 to 1. A higher score favors keeping the reading. |
| **Combined risk** | `max(1 - p, motion_risk)`. A score of 0.5 or higher triggers **WARNING**. Shown after enabling motion reference. |
| **ECG reference** | Reference heart rate for the same window, revealed after the prediction to calculate absolute error. |

**ALLOW** means keep the reading. **WARNING** means it may be unreliable. **Not enabled** and **Not revealed** indicate that the corresponding step has not been run.

Fold 1 includes two selected examples from S10. Example A shows a large error caught by the motion rules; Example B keeps an accurate reading under similar motion strength. These illustrate the decisions; overall performance is measured across all five folds.

**Export image & data** saves the current window's figure and values. **Five-fold comparison** shows the pooled results for all readings, NN only, and NN + motion, regardless of the selected window. **Export comparison** creates their comparison figure and data table. Each export creates PNG, PDF, CSV, and `provenance.json` files in a separate output folder, with a preview and download links on the page.

See [DEMO.md](DEMO.md) for the demo workflow, selected cases, and saved exports. Press **Control+C** to stop the server. Refresh the page after editing `demo/index.html`; restart the server after changing Python code or the run directory.

## How it works

Each window contains eight seconds of PPG and acceleration, with a new window every two seconds. The PPG spectrum provides an initial heart-rate estimate. A reading is labeled accurate when its absolute difference from the ECG reference is at most 10 bpm; larger errors form the other class.

A `StandardScaler` and a **10 → 12 → 1** neural network map ten PPG features to a reliability score. The hidden layer uses `tanh`, and the output uses a sigmoid. The scaler is fitted on the training participants only.

The motion rule combines two quantities:

- `M`: a movement membership score that rises linearly from 0 to 1 as dynamic acceleration RMS rises from 0.04 g to 0.25 g.
- `O`: overlap between the PPG peak and the motion rhythm or its second harmonic, weighted by motion peak concentration.

Training evaluates four policies. Every policy that issues warnings uses the same fixed risk threshold: **risk ≥ 0.5**.

| Policy | Risk score | Role |
|---|---|---|
| All readings (`always_display`) | No warnings | Error before filtering |
| NN only (`nn_fixed_half`) | `1 - p` | Main baseline |
| Motion rules only (`motion_fuzzy_only`) | `min(M, O)` | Separate evaluation of the motion rules |
| NN + motion (`nn_plus_fuzzy`) | `max(1 - p, min(M, O))` | Combined method |

## Five-fold evaluation

The split uses seed `6145`. Each fold has nine training, three validation, and three test participants. All windows from one person stay in one role within a fold. Across five folds, each participant is tested once by a model trained and validated on other people.

| Fold | Test participants | Validation participants | Training windows | Validation windows | Test windows |
|---|---|---|---:|---:|---:|
| 1 | S7, S9, S10 | S3, S6, S14 | 38,966 | 11,465 | 14,266 |
| 2 | S3, S6, S14 | S4, S8, S12 | 40,669 | 12,563 | 11,465 |
| 3 | S4, S8, S12 | S2, S5, S11 | 38,865 | 13,269 | 12,563 |
| 4 | S2, S5, S11 | S1, S13, S15 | 38,294 | 13,134 | 13,269 |
| 5 | S1, S13, S15 | S7, S9, S10 | 37,297 | 14,266 | 13,134 |

The latest run, `runs/retrain_20261129/`, gives these pooled results across all 64,697 test windows:

| Policy | Large-error detection | False-warning rate | Readings retained | MAE of retained readings |
|---|---:|---:|---:|---:|
| All readings | 0.00% | 0.00% | 100.00% | 17.71 bpm |
| NN only | 79.62% | 7.26% | 64.04% | 5.46 bpm |
| NN + motion | 84.41% | 9.36% | 60.87% | 4.71 bpm |

Adding motion rules catches 1,230 more large-error windows and produces 821 more false warnings. It retains fewer readings, with a lower mean absolute error (MAE) among those retained.

Large-error detection is the fraction of windows with error above 10 bpm that trigger a warning. The false-warning rate is the fraction of accurate windows that trigger one. Retention is the fraction of all windows kept. Windows overlap, so these are window-level results from 15 participants.

## Check the data and train

The saved models use scikit-learn 1.7.2. The setup above installs matching versions.

Check the input table and participant splits without training:

```bash
./WristHR_B/bin/python train.py --check-only
```

Train five new models into a new directory:

```bash
./WristHR_B/bin/python train.py --output runs/retrain_new
```

The output directory must not already exist. To display the new models, start `demo_app.py` with `--run runs/retrain_new` and a matching export directory. The default training output, when `--output` is omitted, is `runs/fixed_threshold/`.

| Parameter | Default |
|---|---:|
| `--batch-size` | 200 windows per weight update |
| `--learning-rate` | 0.001 |
| `--max-epochs` | 200 per fold |
| `--patience` | 15 epochs |
| `--min-delta` | 0.001 validation-loss reduction |
| `--seed` | 6145 |
| `--tolerance-bpm` | 10 |

Training uses Adam, L2 regularization of 0.0001, and shuffled windows. Validation loss is the equally weighted mean of the three validation participants' log losses. An improvement of at least `min_delta` from the last patience-reset value resets the counter. Training stops after 15 epochs without this improvement and saves the model with the lowest validation loss. The warning threshold stays at 0.5.

The feature table is loaded into memory, and training uses scikit-learn on the CPU. There is no `num_workers` setting.

## Files and outputs

| Path | Contents |
|---|---|
| `data/subjects/S*.npz` | Synchronized PPG, three-axis acceleration, and ECG-derived reference heart rate |
| `data/processed/windows.csv` | Window features and reference values used for training |
| `data/processed/windows.audit.json` | Window counts and exclusion reasons |
| [DATA.md](DATA.md) | Data source, license, fields, and reconstruction commands |
| `fetch_data.py`, `src/data_source.py` | Verify or rebuild compact recordings from the official data |
| `prepare_windows.py` | Rebuild the feature table from the compact recordings |
| `src/signal_features.py` | PPG features, motion features, and fuzzy rules |
| `src/training.py`, `train.py` | Participant splits, training, evaluation, and saved results |
| `demo_app.py`, `demo/index.html` | Local demo server and interface |
| `src/demo_plot.py` | Window and comparison figures for export |

Each training directory contains `summary.json`, `policy_results.csv`, `splits.json`, and `test_predictions.csv`. Each `fold_1/` through `fold_5/` folder contains its own `model.joblib`, `history.json`, split, metrics, policy table, and predictions. In the summary, `fold_mean` weights folds equally, while `pooled_out_of_fold` computes metrics from all test windows together. The combined prediction table contains each input window exactly once.

## Included saved outputs

`runs/retrain_20261129/` contains the five saved models, training histories, participant splits, predictions and evaluation tables from the final experiment.

`demo_exports/retrain_20261129/` contains one export for each selected example and one overall comparison. Each folder includes PNG/PDF figures, CSV values and a provenance record:

- `example_a/`: Fold 1, S10, window at 9144 s.
- `example_b/`: Fold 1, S10, window at 8552 s.
- `overall_comparison/`: all 64,697 held-out windows across the five folds.

The included data and weights support local inference without downloading the dataset or retraining. The Python environment is created on the receiving computer using the setup commands above.
