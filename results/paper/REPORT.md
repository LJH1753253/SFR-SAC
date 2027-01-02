# SFR-SAC Experimental Report

## Experimental Settings

The physical energy model combines CPU-cycle local energy with PA/circuit uplink energy. The main grid uses `N={50,55,60,65,70}`, five paired deployments, 1,600 training episodes, and a 200-slot episode horizon. Defaults are `eta=0.30`, `d=0.10`, `E_ref=0.02 J`, and `gamma=0`; individual sweeps vary the indicated parameters. Energy is reported in mJ/device/slot, and cost and BFSR in percent. See the [data inventory](R2_4_DATA_AUDIT.md#public-data-inventory) for evaluation counts.

## Main Baseline Comparison

SFR-SAC's mean service-failure cost is below 10% at every tested scale. At `N=70`, it obtains `9.38 +/- 0.16%` cost, `8.59 +/- 0.36 mJ/device/slot`, and `96.23 +/- 2.31%` BFSR. Safe TD3 obtains comparable cost, `9.28 +/- 0.37%`, but higher energy, `10.98 +/- 0.51 mJ`, and lower BFSR, `72.78 +/- 9.92%`. Fixed-penalty SAC reduces cost and increases energy. Vanilla SAC uses less energy but has zero BFSR across the main grid. The [main results table](tables/main_results.csv) also includes the Lyapunov-inspired rule.

## Fair Architecture and Critic Comparison

The server evaluation uses five paired deployments for each learner and three for each fixed-penalty setting. Adding structured critics to TD3 brings energy down from `10.98 +/- 0.51 mJ` to `8.88 +/- 0.35 mJ`, with `9.35 +/- 0.08%` cost and `76.71 +/- 3.67%` BFSR. SFR-SAC uses `8.59 +/- 0.36 mJ` and reaches `96.23 +/- 2.31%` BFSR at comparable mean cost. Adding the split actor to TD3 with structured critics raises mean cost above budget (`10.14 +/- 0.56%`) and reduces BFSR to `56.67 +/- 15.41%`.

In the figures, `SC` denotes Structured Critics and `SA` denotes Split Actor. See the [Fair Critics table](tables/fair_critics.csv) for all variants and deployment counts.

## Per-Slot Optimization

The server comparison uses five paired deployments and 30 evaluation episodes per deployment. The actor obtains `9.38 +/- 0.16%` cost, `8.59 +/- 0.38 mJ`, `96.37 +/- 2.12%` BFSR, and `1.750 +/- 0.013 ms` median decision time. Critic refine obtains `9.79 +/- 0.04%`, `8.36 +/- 0.39 mJ`, and `84.65 +/- 2.26%`, with `246.295 +/- 0.993 ms` median time. Critic scratch obtains `9.86 +/- 0.04%`, `8.53 +/- 0.35 mJ`, and `74.26 +/- 4.91%`, with `1172.968 +/- 1.245 ms`. The full-information numerical optimizer obtains `7.71 +/- 0.33 mJ`, `10.00 +/- 0.00%` cost, `53.22 +/- 0.87%` BFSR, and `130.488 +/- 1.318 ms` median time.

The actor has the highest BFSR and the lowest decision latency among these methods. The numerical optimizer reaches the lowest measured energy at lower BFSR; it is a finite-search reference that uses the simulator model.

## Constraint Regulation and Penalty Analysis

Tighter budgets reduce cost and generally increase energy: `d=0.08` gives `7.08 +/- 0.19%` cost and `9.61 +/- 0.39 mJ`, while `d=0.12` gives `11.41 +/- 0.26%` and `7.92 +/- 0.30 mJ`. In the window-fraction sweep, `eta=0.30` gives `9.38 +/- 0.16%` cost and `8.59 +/- 0.36 mJ`; very small or very large windows increase cost and energy. Background-load results stay close to the nominal point over the tested values. Larger fixed penalties generally lower cost and increase energy.

## CPO Comparison

At `N=70`, CPO `gamma=0` reports `5.72 +/- 0.89%` cost, `12.94 +/- 0.73 mJ`, and `92.78 +/- 5.56%` BFSR. CPO `gamma=0.99` reports `9.29 +/- 4.70%` cost, `12.31 +/- 2.00 mJ`, and `61.48 +/- 48.99%`, while SFR-SAC reports `9.38 +/- 0.16%`, `8.59 +/- 0.36 mJ`, and `96.23 +/- 2.31%`. The [CPO table](tables/cpo.csv) covers both discount settings at all five scales. CPO uses a split actor, with a different critic and update rule from SFR-SAC.

## Immediate vs. Discounted Critics

The horizon comparison varies `gamma` in the generic-critic baselines SAC-MLP, Safe TD3, and Penalty SAC. Penalty SAC changes from `5.31 +/- 0.72%` cost, `11.69 +/- 0.84 mJ`, and `99.41 +/- 0.46%` BFSR at `gamma=0` to `11.43 +/- 0.70%`, `12.74 +/- 1.36 mJ`, and `29.45 +/- 8.83%` at `gamma=0.99`.

## AP Association Ablation

With AP-dependent gains, learned SFR-SAC obtains `9.42 +/- 0.09%` cost in the three-pair control. With AP-independent gains, cost rises to `39.99 +/- 0.26%` and AP-load CV reaches `2.24`. Symmetric gains remove a signal that distinguishes candidate APs; the resulting policy concentrates traffic on a subset of APs. The [AP table](tables/ap.csv) also includes the best-channel AP, AP-independent Safe TD3, and AP-independent MB-greedy controls.

In Fig. 5, `AP-ind.` denotes AP-independent channel gains and `MB` denotes the full-information MB-greedy control.

## Physical Model Mismatch

The [mismatch table](tables/mismatch.csv) compares incorrect and correct SFR assumptions, Safe TD3, and MB-greedy under perturbations to MEC capacity, PA efficiency, CPU cycles per bit, and MEC sharing. Incorrect MEC-capacity and cycles-per-bit assumptions can raise cost above 10% and sharply reduce BFSR. Correcting those assumptions improves feasibility; the energy effect varies with the perturbation.

## Computational Latency

The [standalone benchmark](tables/latency.csv) measures serial inference and action decoding on one Intel Xeon Platinum 8358P CPU thread, as recorded in the [benchmark report](../revision_20261108/data/REVISION_REPORT.md). SFR-SAC initialized-policy median latency is `1.211`, `1.223`, and `1.538 ms` at `N=50,70,200`; the trained `N=70` actor reports `1.231 ms`. Safe TD3 median latency is below `0.4 ms` through `N=200`. The table contains P50, P95, and P99 summaries. Per-slot latency is measured inside the evaluation loop, separately from this benchmark. Neither measurement includes state sensing, signaling, or actuation.

## Additional Ablation Studies

The [tables](tables/), [summaries](summary/), and [deployment-level exports](per_seed/) include the sensitivity sweeps, lambda-update comparisons, failure composition, and rule-based comparisons.

The [Hinge-versus-Linear table](tables/penalty_form.csv) reports `d=0.08,0.10,0.12`. Linear has higher variability at `d=0.08` and `d=0.10`. The [lambda diagnostics](LAMBDA_DIAGNOSTICS.md) report final values and the corresponding update rules.

## Statistical Analysis

Deployment pairs are the unit of replication. Tables report means and sample SD across deployments. Where aligned per-seed records are available, paired differences use nominal 95% t intervals without multiple-comparison correction. An interval spanning zero is inconclusive for a difference.

## Scope

The failure budget applies to the aggregate cost, not individual devices. The SFR-SAC Fair Critics result has device-failure P95 `27.85%`. The immediate critic (`gamma=0`) predicts slot outcomes, and the dual update uses empirical cost statistics. The numerical and MB-greedy baselines have access to simulator-model information unavailable to the learned actor.
