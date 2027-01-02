# Reproducibility Notes

## Main study

- physical CPU-cycle local energy and PA/circuit TDMA-airtime energy;
- AP-dependent geometry, heterogeneous fixed CPU frequencies, bursty workload
  dynamics, and one-shot slot completion;
- `eta=0.30`, `d=0.10`, `E_ref=0.02 J`, and `gamma=0`;
- 1,600 training episodes, 200 slots per episode, and 100 final evaluation
  episodes;
- five paired deployments: layout seeds 1000--1004 and training seeds 0--4.

## Evaluation protocols

The Per-slot comparison uses five paired deployments and 30 evaluation
episodes per deployment. Fair Critics uses five deployments for the learner
comparison and three for the structured fixed-penalty settings. The model
mismatch, reward horizon, AP association, and penalty-form controls use three
deployments per setting. See the [data inventory](../results/paper/R2_4_DATA_AUDIT.md#public-data-inventory)
and [experiment protocol](../EXPERIMENT_PROTOCOL.md) for setting-specific counts.

## State, action, and metrics

The state and action dimensions are `4N + M + 8 + NM` and `2N + NM`, respectively.
For `N=70` and `M=6`, the state dimension is 714 and the action dimension is 560. The action contains
continuous offloading and transmit-power branches and an AP-association branch
executed as one-hot AP choices.

The aggregate budget-feasible slot ratio (BFSR) is the fraction of evaluation
slots whose composite service-failure cost does not exceed `d`. It is not a
per-device reliability guarantee.

To resume interrupted training, use the original run directory with its
checkpoint and replay state.
