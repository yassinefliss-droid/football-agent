# LLM-as-a-Judge vs human annotations

38 answers, 38 annotated (human-validated), 6 judge configurations.

Spearman rho, bootstrap 95% CI in brackets. With so few questions the CI is wide: read the sign and the order of magnitude, not the second decimal.

## Judge vs human

| Tool / judge | Faithfulness | Relevance |
|---|---|---|
| custom/gemma | +0.03 [-0.21, +0.37] (n=38) | n/a (n=38) |
| custom/qwen | -0.05 [-0.36, +0.29] (n=38) | n/a (n=38) |
| deepeval/gemma | +0.02 [-0.26, +0.38] (n=38) | n/a (n=38) |
| deepeval/qwen | +0.16 [-0.13, +0.47] (n=38) | n/a (n=38) |
| giskard/gemma | n/a (n=38) | n/a (n=38) |
| giskard/qwen | -0.31 [-0.45, -0.18] (n=38) | n/a (n=38) |

## Judge vs automatic check (factual correctness, sanity check)

| Tool / judge | Faithfulness | Relevance |
|---|---|---|
| custom/gemma | -0.05 [-0.11, -0.03] (n=38) | n/a (n=38) |
| custom/qwen | +0.16 [+0.11, +0.34] (n=38) | -0.05 [-0.11, -0.03] (n=38) |
| deepeval/gemma | -0.08 [-0.17, -0.05] (n=38) | n/a (n=38) |
| deepeval/qwen | +0.17 [+0.09, +0.35] (n=38) | -0.03 [-0.08, -0.03] (n=38) |
| giskard/gemma | n/a (n=38) | -0.04 [-0.10, -0.03] (n=38) |
| giskard/qwen | -0.08 [-0.18, -0.06] (n=38) | -0.03 [-0.09, -0.03] (n=38) |

## Agreement between judges (does the choice of judge change the scores?)

| Pair | Faithfulness | Relevance |
|---|---|---|
| custom/gemma vs custom/qwen | +0.37 [+0.16, +0.59] (n=38) | n/a (n=38) |
| custom/gemma vs deepeval/gemma | +0.32 [-0.09, +0.72] (n=38) | n/a (n=38) |
| custom/gemma vs deepeval/qwen | +0.27 [+0.08, +0.48] (n=38) | n/a (n=38) |
| custom/gemma vs giskard/gemma | n/a (n=38) | n/a (n=38) |
| custom/gemma vs giskard/qwen | +0.08 [-0.19, +0.48] (n=38) | n/a (n=38) |
| custom/qwen vs deepeval/gemma | +0.59 [+0.37, +0.76] (n=38) | n/a (n=38) |
| custom/qwen vs deepeval/qwen | +0.23 [-0.11, +0.54] (n=38) | -0.05 [-0.11, -0.03] (n=38) |
| custom/qwen vs giskard/gemma | n/a (n=38) | -0.07 [-0.13, -0.03] (n=38) |
| custom/qwen vs giskard/qwen | +0.08 [-0.26, +0.40] (n=38) | -0.05 [-0.10, -0.03] (n=38) |
| deepeval/gemma vs deepeval/qwen | +0.42 [+0.11, +0.66] (n=38) | n/a (n=38) |
| deepeval/gemma vs giskard/gemma | n/a (n=38) | n/a (n=38) |
| deepeval/gemma vs giskard/qwen | +0.24 [-0.15, +0.62] (n=38) | n/a (n=38) |
| deepeval/qwen vs giskard/gemma | n/a (n=38) | -0.04 [-0.09, -0.03] (n=38) |
| deepeval/qwen vs giskard/qwen | +0.39 [+0.09, +0.64] (n=38) | -0.03 [-0.08, -0.03] (n=38) |
| giskard/gemma vs giskard/qwen | n/a (n=38) | +0.70 [+0.48, +1.00] (n=38) |
