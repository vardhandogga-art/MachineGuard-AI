# Learn and extend MachineGuard AI

Start by opening `machineguard/data.py`, then `train.py`, then `predict.py`, and finally `app.py`.

## Concepts to understand

1. Features are the measurements available to the model; labels are the known outcomes used in training.
2. Logistic regression learns a linear decision function, while a random forest combines many decision trees to capture nonlinear relationships.
3. Class weighting makes mistakes on rare failure cases more influential in training.
4. Validation data is used for model and threshold selection; the held-out test data is reserved for evaluation.
5. Precision measures the fraction of alerts that are correct. Recall measures the fraction of actual failures flagged. F1 combines the two with a harmonic mean.
6. A model score is not necessarily a trustworthy failure probability. Calibration and real-world validation are separate tasks.
7. Target leakage means training with information that is not available at the time of intended prediction. Failure-mode labels are omitted for this reason.

## Your own contributions

- Run the UCI training command and explain the confusion matrix in your own words.
- Add temperature difference as a derived feature using the training pipeline, and compare results on validation data. Do not repeatedly tune against the test split.
- Add an exploratory visualization or dashboard feature yourself.
- Capture an actual screenshot, add it to the README, and document what you changed.
- Commit your changes separately so your GitHub history shows the work you performed.

## Interview practice

- Why is accuracy insufficient for this problem?
- Why are the failure-mode labels excluded?
- How is the threshold chosen, and why not use test data for that?
- What is the tradeoff between false positives and false negatives?
- What would you need to demonstrate before using this system in a real factory?

## Resume description (after running and extending the project)

MachineGuard AI — Industrial Machine-Failure Classification

- Implemented a reproducible sensor-data classification pipeline comparing logistic regression and random forest with class weighting and validation-based threshold selection.
- Developed or extended an interactive Streamlit dashboard with CSV-based batch inference and evaluation visualizations.
- Evaluated classification performance with precision, recall, F1 and a held-out confusion matrix.

Adapt the verbs to accurately describe your contributions and note AI assistance as appropriate. Include measured benchmark results only after running the benchmark yourself.
