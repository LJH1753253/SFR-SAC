# Lambda Diagnostics

## Recorded result

The Hinge and Linear penalty table reports the following final lambda means at `N=70`:

| Penalty | d=0.08 | d=0.10 | d=0.12 |
|---|---:|---:|---:|
| Hinge | 3.42 +/- 0.11 | 2.95 +/- 0.10 | 2.57 +/- 0.05 |
| Linear | 1.05 +/- 0.55 | 3.29 +/- 2.21 | 5.40 +/- 0.78 |

Mean final lambda increases with the tested budget for Linear and decreases for Hinge. Linear also exhibits greater variability in cost and energy in the [penalty-form table](tables/penalty_form.csv).

## Code facts

The current implementation sets `cost_limit=d` and selects `penalty_mode` in `revision/variants.py`. In `agents/safe_sac_agent.py`, the actor penalty is:

- Hinge: `lambda * cost_coef * max(Qc-d, 0)`;
- Linear: `lambda * cost_coef * (Qc-d)`.

The batch dual statistic is the mean replay cost (or the selected policy-cost statistic), and the update uses `diff=statistic-d`. Adaptive updates use `lambda_lr*1.5` for positive `diff` and `lambda_lr*0.8` otherwise, followed by clipping to `[0.01,50]`.

## Interpretation

Changing `d` affects both the dual update and the actor objective, which can change the learned policy, critic predictions, and replay distribution. The public data record final lambda values, so they show the differences across budgets but not how those differences developed during training.
