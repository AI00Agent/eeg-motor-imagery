# Cross-subject generalisation in motor imagery EEG classification

**Question:** How well do models trained on some people classify left vs right fist imagery in an unseen person, and how much does performance vary between people?

## Method
- Data: PhysioNet EEGMMIDB v1.0.0, 64 channels, 160 Hz, runs 4, 8, 12
- Excluded subjects: 88, 92, 100, 104
- Band-pass 4-38 Hz, epochs 0.5 to 3.5 s after the cue
- Models: CSP + SVM (8-30 Hz), mu and beta band power + SVM, EEGNet-style CNN
- Evaluation: Leave-One-Subject-Out. Metrics: balanced accuracy, macro F1
- Hyperparameters are fixed in advance. Do not tune them on held-out subjects.

## Run (Windows PowerShell)
    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    pip install -r requirements.txt
    python -m src.run --subjects 10 --models csp_svm bandpower_svm
    python -m src.run --subjects 10 --out results_all

## Results
Pilot on subjects 1 to 10 (mean balanced accuracy, chance = 0.50)

| Evaluation | CSP + SVM | Band power + SVM |
|---|---|---|
| Within subject (leave one run out) | 0.642 | not run |
| Unseen subject | 0.502 | 0.523 |
| Unseen subject with Euclidean alignment | 0.606 | 0.572 |

Alignment uses all unlabelled trials from the test subject.
It was added after seeing the first results, so it still needs
confirmation on new subjects. EEGNet has not been run.

To reproduce: run `python -m src.run --subjects 10 --models csp_svm bandpower_svm`,
then `python check.py` and `python align.py`.

## Limitations
- About 45 trials per subject, one dataset, no subject-specific calibration
- A single seed for EEGNet

