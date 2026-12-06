# Demo guide

This demo uses the saved models in `runs/retrain_20261129/` to check the reliability of wrist heart-rate readings. The neural network evaluates an 8-second PPG window; motion rules can add a warning. ECG is revealed afterward to check the error.

## Start the demo

```bash
# Run from the project folder containing train.py.

./WristHR_B/bin/python demo_app.py \
  --run runs/retrain_20261129 \
  --output demo_exports/retrain_20261129
```

Open <http://127.0.0.1:8765> and leave the terminal running. Press **Control+C** in that terminal to stop the service. If a previous instance is running, stop it before starting this one.

The **Model fold** selector loads the corresponding saved model and its three test participants. Fold 1 has two preset examples; all five folds also allow manual window selection. **Five-fold comparison** shows the pooled results across all folds, regardless of the current window selection.

## Example values

Both examples use the Fold 1 model and test participant S10. The start time is the position within the recording; each example is still an 8-second window.

| Value | Example A | Example B |
|---|---:|---:|
| Start time | 9144 s (152:24) | 8552 s (142:32) |
| Wrist PPG heart rate | 59.06 bpm | 86.25 bpm |
| ECG reference | 98.05 bpm | 87.43 bpm |
| Absolute error | 38.99 bpm | 1.18 bpm |
| Neural reliability | 0.838 | 0.929 |
| NN decision | ALLOW | ALLOW |
| Dynamic acceleration RMS | 0.321 g | 0.320 g |
| PPG-motion rhythm overlap | 0.689 | 0.000 |
| Motion risk | 0.689 | 0.000 |
| Combined risk | 0.689 | 0.071 |
| Combined decision | WARNING | ALLOW |

These examples were selected after testing to illustrate the decisions. They have similar movement strength but different rhythm overlap. Selection details are in [the case record](demo/case_selection_retrain_20261129.json). Overall performance is measured using all 64,697 held-out windows from 15 participants.

## Performance summary

**Large-error detection** rises from **79.62% to 84.41%**. False warnings rise from **7.26% to 9.36%**, while the proportion of readings kept falls from **64.04% to 60.87%**. The mean absolute error among kept readings falls from **5.46 to 4.71 bpm**.

A large error means the wrist estimate differs from the ECG reference by more than 10 bpm. The system decides whether to keep a reading or warn about it; it does not change the heart-rate estimate. ECG is used to check the prediction, not as an input to it.

## Export and inspect results

Use **Export image & data** for the selected window, or **Export comparison** for the five-fold results. The saved final examples are in `demo_exports/retrain_20261129/example_a/` and `example_b/`; the pooled comparison is in `overall_comparison/`.

| Button | Files | Content |
|---|---|---|
| **Export comparison** | `overall_comparison.png`, `.pdf`, `.csv` | Pooled results for All readings, NN only, and NN + motion |
| **Export image & data** | `window_result.png`, `.pdf`, `.csv` | The selected window, its prediction, and the motion/ECG information revealed so far |
| Both export actions | `provenance.json` | Source run, input/model hashes, fold information, and thresholds |

With the command above, each export creates a new subfolder inside `demo_exports/retrain_20261129/`. PNG figures are 1920 × 1080. The CSV proportion fields use values from 0 to 1.
