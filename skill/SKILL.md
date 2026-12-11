---
name: leakage-guard
description: Audit a machine-learning or chemometrics validation for data leakage. Use when the user shares a dataset or model with suspiciously high R2 or accuracy, mentions batches, lots, replicates, spectra (NIR, Raman, XRPD), PLS, or cross-validation on pharma/analytical data, or asks "is my validation valid?". Checks group overlap between train and test, duplicate rows, and the gap between random KFold and GroupKFold.
---

# leakage-guard

Replicates of the same sample, or samples from the same batch, are not independent. If they land on both sides of a train/test split, the model memorizes the batch and the reported R² is fiction.

## When to use
- A reported R², Q², RMSEP or accuracy looks too good for the problem.
- Data has a natural grouping: batch/lot, patient/subject, sample with replicates, instrument day.
- The user does PLS/ML on spectra or analytical measurements and validates with random `KFold` or `train_test_split`.

## Workflow
1. Ask which column identifies the group (batch, lot, sample ID) and which is the target. If unclear, propose candidates from the column names and state the assumption.
2. Run the audit (`pip install git+https://github.com/netoquimico/leakage-guard`):
   `leakage-guard data.csv --target y --group batch`
3. Read the three findings:
   - **group_overlap**: groups present in both train and test.
   - **duplicates**: identical rows shared between train and test.
   - **optimism_gap**: R² under random KFold minus R² under GroupKFold.
4. Report the numbers exactly as returned. Never round a failing result into a pass.
5. If any check is `critical`: tell the user the original metric is not trustworthy, show the grouped R² as the honest estimate, and propose `GroupKFold` / `LeaveOneGroupOut` (inside a Pipeline so scaling and feature selection are fitted only on the training fold).

## Rules
- The grouped metric is the one to report. The random-KFold number is shown only to quantify the optimism.
- A high gap does not prove the model is useless; it proves the validation was not measuring generalization to new batches.
- Do not invent group structure. If the user cannot say which rows are replicates, say the audit cannot be completed.
- Never upload the user's data anywhere; run locally.

## Output format
One line per check with status (OK / WARN / FAIL), then a 2–3 sentence plain-language verdict and the recommended next step.
