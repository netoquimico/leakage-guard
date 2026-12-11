# leakage-guard

**Is your R² too good to be true?** `leakage-guard` is a small Python tool and an AI skill (`SKILL.md`) that audits a validation for data leakage in chemometrics, spectroscopy and pharma R&D data, where replicates and batches are everywhere.

It runs three checks:

| Check | What it catches |
|---|---|
| `group_overlap` | Batches / lots / replicate sets present in both train and test |
| `duplicates` | Identical rows shared between train and test |
| `optimism_gap` | R² with random KFold vs GroupKFold. A large gap means the validation is optimistic |

## Quick start
```bash
pip install .
python examples/make_demo_data.py
leakage-guard examples/demo_leaky.csv --target y --group batch
```
Output on the bundled synthetic demo (40 batches × 6 replicates):
```
[FAIL] group_overlap: 30 group(s) appear in both train and test (100% of test groups)...
[ OK ] duplicates: No identical rows shared between train and test.
[FAIL] optimism_gap: R2 random KFold = 0.986; R2 GroupKFold = -0.556; gap = 1.542...
```
Same data, same model: 0.99 with random splits, negative when the model must predict an unseen batch.

Exit code is `1` when any check is critical, so it works in CI.

## As a Python library
```python
from leakage_guard import audit
findings = audit(df, target="y", group="batch")
```

## As an AI skill
Copy `skill/SKILL.md` into your Claude skills folder (or upload it where your app supports skills). The assistant will then ask for the group column, run the audit and explain the verdict.

## Honest limits
- Detects *group* and *duplicate* leakage. It does not detect leakage from preprocessing fitted on all data (scaling, feature selection) or target leakage in the features themselves.
- The demo data is synthetic and exaggerated on purpose. Real data usually shows smaller gaps.
- Uses a RandomForest by default; pass your own `model_factory` to `check_optimism_gap` (e.g. PLS).

## Português
Ferramenta e skill de IA que audita vazamento de dados em validação de modelos (quimiometria, espectroscopia, P&D farmacêutico): replicatas e lotes dos dois lados do split inflam o R². Uso: `leakage-guard dados.csv --target y --group lote`.

## License
MIT. Author: José Antônio do Nascimento Neto, Ph.D.
