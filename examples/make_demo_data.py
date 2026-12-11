"""Synthetic demo: 40 batches x 6 replicates; each batch has its own offset, so
replicates are near-copies. Random CV looks great (R2 high); grouped CV does not."""
import numpy as np, pandas as pd
rng = np.random.default_rng(42)
rows = []
for b in range(40):
    batch_effect = rng.normal(0, 3, 20)          # batch-specific spectral signature
    y_batch = rng.normal(50, 10)                 # target depends on the batch, not on features
    for r in range(6):
        x = batch_effect + rng.normal(0, 0.05, 20)
        rows.append({"batch": f"B{b:02d}", "y": y_batch + rng.normal(0, 0.3),
                     **{f"x{i}": v for i, v in enumerate(x)}})
pd.DataFrame(rows).to_csv("examples/demo_leaky.csv", index=False)
print("wrote examples/demo_leaky.csv")
