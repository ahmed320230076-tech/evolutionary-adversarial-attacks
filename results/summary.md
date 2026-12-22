# Result tables

Generated from the CSV files by `evoattack report`.

## main

| Target | Attack | Success, one run [95% CI] | Mean over seeds (range) | L2 | L2 at first success | Queries to first success | Queries spent |
|---|---|---|---|---|---|---|---|
| Baseline MLP | GA | 0.85 [0.77, 0.91] | 0.83 (0.82-0.85) | 0.58 | 1.02 | 134 | 1683 |
| Baseline MLP | Two-phase GA | 1.00 [0.96, 1.00] | 1.00 (1.00-1.00) | 0.63 | 1.06 | 148 | 1654 |
| Baseline MLP | Random-sign | 0.93 [0.86, 0.97] | 0.93 (0.91-0.96) | 1.58 | 1.62 | 98 | 231 |
| Baseline MLP | SimBA | 1.00 [0.96, 1.00] | 1.00 (1.00-1.00) | 1.01 | 1.01 | 33 | 33 |
| Baseline MLP | SimBA + shrink | 1.00 [0.96, 1.00] | 1.00 (1.00-1.00) | 0.59 | 1.01 | 33 | 1830 |
| Baseline MLP | GP | 0.86 [0.78, 0.91] | - | 1.65 | 1.65 | 1 | 1 |
| Soft-voting ensemble | GA | 0.99 [0.95, 1.00] | 0.99 (0.99-1.00) | 0.80 | 1.14 | 350 | 1663 |
| Soft-voting ensemble | Two-phase GA | 0.98 [0.93, 0.99] | 0.99 (0.98-1.00) | 0.80 | 1.15 | 343 | 1681 |
| Soft-voting ensemble | Random-sign | 0.68 [0.58, 0.76] | 0.72 (0.68-0.75) | 1.60 | 1.62 | 233 | 696 |
| Soft-voting ensemble | SimBA | 0.99 [0.95, 1.00] | 0.99 (0.99-1.00) | 1.39 | 1.39 | 53 | 54 |
| Soft-voting ensemble | SimBA + shrink | 0.99 [0.95, 1.00] | 0.99 (0.99-1.00) | 0.82 | 1.39 | 53 | 1818 |
| Soft-voting ensemble | GP | 0.54 [0.44, 0.63] | - | 1.62 | 1.62 | 1 | 1 |

## common

| Target | Images | GA L2 | Two-phase GA L2 | Random-sign L2 | SimBA L2 | SimBA + shrink L2 |
|---|---|---|---|---|---|---|
| Baseline MLP | 84 | 0.58 | 0.58 | 1.57 | 0.97 | 0.53 |
| Soft-voting ensemble | 68 | 0.68 | 0.67 | 1.60 | 1.24 | 0.64 |

## clean

| Model | Test accuracy | Accuracy on the attacked images | Median clean margin | Share with margin above 0.99 |
|---|---|---|---|---|
| Baseline MLP | 0.976 | 1.00 | 0.9996 | 0.76 |
| SVM | 0.984 | 1.00 | 0.9613 | 0.02 |
| kNN | 0.978 | 1.00 | 1.0000 | 0.93 |
| RF | 0.960 | 0.99 | 0.7800 | 0.02 |
| LogReg | 0.956 | 0.98 | 0.9496 | 0.08 |
| MLP2 | 0.976 | 1.00 | 0.9999 | 0.86 |
| Soft-voting ensemble | 0.982 | 1.00 | 0.9341 | 0.00 |
| Hard-voting ensemble | 0.978 | 1.00 | - | - |

## members

| Member | Images | GA success by the model's label, mean (range) | By its probabilities | L2 |
|---|---|---|---|---|
| SVM | 100 | 0.37 (0.31-0.41) | 1.00 (0.99-1.00) | 0.70 |
| kNN | 100 | 0.30 (0.26-0.33) | 0.30 (0.26-0.33) | 0.62 |
| RF | 99 | 1.00 (1.00-1.00) | 1.00 (1.00-1.00) | 0.46 |
| LogReg | 98 | 1.00 (0.99-1.00) | 1.00 (0.99-1.00) | 0.71 |
| MLP2 | 100 | 0.78 (0.74-0.80) | 0.78 (0.74-0.80) | 0.59 |

## paired

| Target | A | B | A rate | B rate | Only A | Only B | McNemar p |
|---|---|---|---|---|---|---|---|
| Baseline MLP | GA | Two-phase GA | 0.85 | 1.00 | 0 | 15 | 6.1e-05 |
| Baseline MLP | GA | Random-sign | 0.85 | 0.93 | 1 | 9 | 0.021 |
| Baseline MLP | GA | SimBA | 0.85 | 1.00 | 0 | 15 | 6.1e-05 |
| Baseline MLP | GA | GP | 0.85 | 0.86 | 10 | 11 | 1.000 |
| Soft-voting ensemble | GA | Two-phase GA | 0.99 | 0.98 | 1 | 0 | 1.000 |
| Soft-voting ensemble | GA | Random-sign | 0.99 | 0.68 | 31 | 0 | 9.3e-10 |
| Soft-voting ensemble | GA | SimBA | 0.99 | 0.99 | 0 | 0 | 1.000 |
| Soft-voting ensemble | GA | GP | 0.99 | 0.54 | 45 | 0 | 5.7e-14 |
| both | GA on Baseline MLP | GA on Soft-voting ensemble | 0.85 | 0.99 | 0 | 14 | 1.2e-04 |
| both | Two-phase GA on Baseline MLP | Two-phase GA on Soft-voting ensemble | 1.00 | 0.98 | 2 | 0 | 0.500 |
| both | Random-sign on Baseline MLP | Random-sign on Soft-voting ensemble | 0.93 | 0.68 | 25 | 0 | 6.0e-08 |
| both | SimBA on Baseline MLP | SimBA on Soft-voting ensemble | 1.00 | 0.99 | 1 | 0 | 1.000 |
| both | GP on Baseline MLP | GP on Soft-voting ensemble | 0.86 | 0.54 | 32 | 0 | 4.7e-10 |

## l2

| Target | Seed | Two-phase GA against | Images fooled by both | Two-phase L2 | Other L2 | Two-phase smaller | Other smaller | Sign test p |
|---|---|---|---|---|---|---|---|---|
| Baseline MLP | 0 | SimBA + shrink | 100 | 0.63 | 0.59 | 10 | 90 | 3.1e-17 |
| Baseline MLP | 0 | SimBA | 100 | 0.63 | 1.02 | 100 | 0 | 1.6e-30 |
| Baseline MLP | 1 | SimBA + shrink | 100 | 0.64 | 0.58 | 13 | 87 | 1.3e-14 |
| Baseline MLP | 1 | SimBA | 100 | 0.64 | 0.99 | 99 | 1 | 1.6e-28 |
| Baseline MLP | 2 | SimBA + shrink | 100 | 0.63 | 0.59 | 17 | 83 | 1.3e-11 |
| Baseline MLP | 2 | SimBA | 100 | 0.63 | 1.01 | 100 | 0 | 1.6e-30 |
| Baseline MLP | 3 | SimBA + shrink | 100 | 0.63 | 0.59 | 17 | 83 | 1.3e-11 |
| Baseline MLP | 3 | SimBA | 100 | 0.63 | 1.00 | 98 | 2 | 8.0e-27 |
| Baseline MLP | 4 | SimBA + shrink | 100 | 0.63 | 0.58 | 11 | 89 | 2.5e-16 |
| Baseline MLP | 4 | SimBA | 100 | 0.63 | 1.02 | 99 | 1 | 1.6e-28 |
| Soft-voting ensemble | 0 | SimBA + shrink | 98 | 0.79 | 0.80 | 36 | 62 | 0.011 |
| Soft-voting ensemble | 0 | SimBA | 98 | 0.79 | 1.37 | 98 | 0 | 6.3e-30 |
| Soft-voting ensemble | 1 | SimBA + shrink | 98 | 0.79 | 0.81 | 37 | 61 | 0.020 |
| Soft-voting ensemble | 1 | SimBA | 98 | 0.79 | 1.38 | 98 | 0 | 6.3e-30 |
| Soft-voting ensemble | 2 | SimBA + shrink | 99 | 0.80 | 0.83 | 45 | 54 | 0.422 |
| Soft-voting ensemble | 2 | SimBA | 99 | 0.80 | 1.41 | 99 | 0 | 3.2e-30 |
| Soft-voting ensemble | 3 | SimBA + shrink | 99 | 0.79 | 0.82 | 37 | 62 | 0.015 |
| Soft-voting ensemble | 3 | SimBA | 99 | 0.79 | 1.39 | 99 | 0 | 3.2e-30 |
| Soft-voting ensemble | 4 | SimBA + shrink | 99 | 0.80 | 0.80 | 36 | 63 | 0.009 |
| Soft-voting ensemble | 4 | SimBA | 99 | 0.80 | 1.39 | 99 | 0 | 3.2e-30 |

## gp

| Target | Seed | Train | Test | Size | Depth | Queries | Chosen |
|---|---|---|---|---|---|---|---|
| Baseline MLP | 1 | 0.68 | 0.39 | 8 | 5 | 86340 |  |
| Baseline MLP | 2 | 0.90 | 0.86 | 23 | 6 | 144000 | yes |
| Baseline MLP | 3 | 0.87 | 0.86 | 6 | 5 | 78840 |  |
| Baseline MLP | 4 | 0.68 | 0.39 | 3 | 2 | 54600 |  |
| Baseline MLP | 5 | 0.70 | 0.54 | 8 | 4 | 96000 |  |
| Soft-voting ensemble | 1 | 0.40 | 0.29 | 8 | 4 | 82920 |  |
| Soft-voting ensemble | 2 | 0.22 | 0.14 | 13 | 4 | 69540 |  |
| Soft-voting ensemble | 3 | 0.60 | 0.54 | 11 | 5 | 131760 | yes |
| Soft-voting ensemble | 4 | 0.20 | 0.15 | 9 | 5 | 102720 |  |
| Soft-voting ensemble | 5 | 0.12 | 0.04 | 3 | 2 | 53700 |  |

| Target | Test success, mean (range) | Queries, all seeds | Queries, chosen seed |
|---|---|---|---|
| Baseline MLP | 0.61 (0.39-0.86) | 459780 | 144000 |
| Soft-voting ensemble | 0.23 (0.04-0.54) | 440640 | 131760 |

## breakeven

| Target | Compared with | Images, chosen seed only | Images, all seeds |
|---|---|---|---|
| Baseline MLP | GA | 86 | 273 |
| Baseline MLP | Two-phase GA | 87 | 278 |
| Baseline MLP | Random-sign | 623 | 1990 |
| Baseline MLP | SimBA | 4390 | 14016 |
| Baseline MLP | SimBA + shrink | 79 | 251 |
| Soft-voting ensemble | GA | 79 | 265 |
| Soft-voting ensemble | Two-phase GA | 78 | 262 |
| Soft-voting ensemble | Random-sign | 189 | 633 |
| Soft-voting ensemble | SimBA | 2426 | 8113 |
| Soft-voting ensemble | SimBA + shrink | 72 | 242 |

## epsilon

| eps | GA baseline | GA ensemble | GA p (largest) | Two-phase GA baseline | Two-phase GA ensemble | Two-phase GA p (largest) | SimBA baseline | SimBA ensemble | SimBA p (largest) | GP baseline | GP ensemble | GP p |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.05 | 0.15 | 0.05 | 0.004 | 0.15 | 0.05 | 0.002 | 0.17 | 0.06 | 9.8e-04 | 0.01 | 0.00 | 1.000 |
| 0.10 | 0.43 | 0.27 | 1.2e-04 | 0.50 | 0.26 | 9.5e-07 | 0.55 | 0.28 | 3.0e-08 | 0.04 | 0.00 | 0.125 |
| 0.15 | 0.61 | 0.50 | 0.096 | 0.91 | 0.51 | 3.6e-12 | 0.92 | 0.56 | 2.9e-11 | 0.20 | 0.05 | 6.1e-05 |
| 0.20 | 0.73 | 0.88 | 7.3e-04 | 1.00 | 0.89 | 9.8e-04 | 1.00 | 0.91 | 0.008 | 0.64 | 0.18 | 2.8e-14 |
| 0.25 | 0.84 | 0.99 | 1.2e-04 | 1.00 | 0.99 | 1.000 | 1.00 | 0.99 | 1.000 | 0.86 | 0.54 | 4.7e-10 |
| 0.30 | 0.94 | 1.00 | 0.062 | 1.00 | 1.00 | 1.000 | 1.00 | 1.00 | 1.000 | 0.89 | 0.79 | 0.002 |
| 0.40 | 0.99 | 1.00 | 1.000 | 1.00 | 1.00 | 1.000 | 1.00 | 1.00 | 1.000 | 0.89 | 0.89 | 1.000 |

## budget

| Target | Attack | 30 queries | 90 queries | 300 queries | 900 queries | 1830 queries |
|---|---|---|---|---|---|---|
| Baseline MLP | GA | 0.21 | 0.37 | 0.72 | 0.83 | 0.83 |
| Baseline MLP | Two-phase GA | 0.21 | 0.38 | 0.86 | 1.00 | 1.00 |
| Baseline MLP | Random-sign | 0.63 | 0.74 | 0.85 | 0.91 | 0.93 |
| Baseline MLP | SimBA | 0.45 | 1.00 | 1.00 | 1.00 | 1.00 |
| Soft-voting ensemble | GA | 0.08 | 0.19 | 0.53 | 0.94 | 0.99 |
| Soft-voting ensemble | Two-phase GA | 0.08 | 0.20 | 0.53 | 0.94 | 0.99 |
| Soft-voting ensemble | Random-sign | 0.33 | 0.44 | 0.57 | 0.64 | 0.72 |
| Soft-voting ensemble | SimBA | 0.14 | 0.94 | 0.99 | 0.99 | 0.99 |

## ablation

| GA variant | Success, mean (range) | L2 | L2 at first success | Queries |
|---|---|---|---|---|
| full GA | 0.83 (0.82-0.85) | 0.58 | 1.02 | 1683 |
| no crossover | 0.83 (0.80-0.85) | 0.64 | 1.04 | 1801 |
| no mutation | 0.70 (0.67-0.72) | 0.76 | 0.99 | 1089 |
| no elitism | 0.81 (0.79-0.82) | 0.62 | 1.01 | 1481 |
| no L2 term | 1.00 (1.00-1.00) | 0.95 | 1.06 | 589 |

| GP variant | Size | Depth | Train | Test, mean (range) | Test, chosen seed |
|---|---|---|---|---|---|
| with parsimony | 9.6 | 4.4 | 0.77 | 0.61 (0.39-0.86) | 0.86 |
| no parsimony | 16.2 | 5.8 | 0.76 | 0.58 (0.40-0.85) | 0.85 |

## holdout

| Attack | Images | Success, mean (range) | L2 | Two-phase L2, same images | Queries spent | p against two-phase (largest) |
|---|---|---|---|---|---|---|
| GA | 339 | 0.842 (0.832-0.855) | 0.56 | 0.56 | 1680 | 3.6e-15 |
| Two-phase GA | 339 | 1.000 (1.000-1.000) | - | - | 1661 | - |
| Random-sign | 339 | 0.932 (0.912-0.941) | 1.57 | 0.59 | 241 | 1.9e-06 |
| SimBA | 339 | 1.000 (1.000-1.000) | 0.98 | 0.61 | 31 | 1.000 |
| SimBA + shrink | 339 | 1.000 (1.000-1.000) | 0.57 | 0.61 | 1830 | 1.000 |

## holdout_l2

| Target | Seed | Two-phase GA against | Images fooled by both | Two-phase L2 | Other L2 | Two-phase smaller | Other smaller | Sign test p |
|---|---|---|---|---|---|---|---|---|
| Baseline MLP | 0 | SimBA + shrink | 339 | 0.61 | 0.57 | 42 | 297 | 1.9e-48 |
| Baseline MLP | 0 | SimBA | 339 | 0.61 | 0.99 | 337 | 2 | 1.0e-97 |
| Baseline MLP | 1 | SimBA + shrink | 339 | 0.61 | 0.57 | 50 | 289 | 5.1e-42 |
| Baseline MLP | 1 | SimBA | 339 | 0.61 | 0.99 | 339 | 0 | 1.8e-102 |
| Baseline MLP | 2 | SimBA + shrink | 339 | 0.61 | 0.57 | 43 | 296 | 1.3e-47 |
| Baseline MLP | 2 | SimBA | 339 | 0.61 | 0.98 | 336 | 3 | 1.2e-95 |
| Baseline MLP | 3 | SimBA + shrink | 339 | 0.61 | 0.57 | 55 | 284 | 2.4e-38 |
| Baseline MLP | 3 | SimBA | 339 | 0.61 | 0.98 | 337 | 2 | 1.0e-97 |
| Baseline MLP | 4 | SimBA + shrink | 339 | 0.62 | 0.57 | 51 | 288 | 2.9e-41 |
| Baseline MLP | 4 | SimBA | 339 | 0.62 | 0.98 | 336 | 3 | 1.2e-95 |

## knn

| Attack on k-NN | Success | Queries to first success | Queries spent | L2 | p against nearest-class |
|---|---|---|---|---|---|
| GA | 0.30 (0.26-0.33) | 315 | 1796 | 0.62 | 1.1e-19 |
| Two-phase GA | 0.39 (0.37-0.43) | 421 | 1799 | 0.69 | 8.9e-16 |
| Random-sign | 0.53 (0.51-0.56) | 313 | 1029 | 1.61 | 1.8e-12 |
| SimBA | 0.12 (0.12-0.12) | 61 | 88 | 1.10 | 4.1e-25 |
| GA, no L2 term | 0.39 (0.37-0.43) | 421 | 1463 | 1.00 | 8.9e-16 |
| Nearest-class | 0.94 | 53 | 159 | 1.13 | - |

Fooled by at least one attack: 94 of 100 images.

## defense

| Model | Training images | of which adversarial | Test accuracy | Attacked images |
|---|---|---|---|---|
| before | 1078 | 0 | 0.976 | 1.00 |
| after | 2016 | 938 | 0.971 | 1.00 |

Hardening attacked 1078 training images with 1794900 queries.

| Attack | Success before | Success after | L2 before | L2 after | Paired images | McNemar p (largest of seeds) |
|---|---|---|---|---|---|---|
| GA | 0.83 (0.82-0.85) | 0.70 (0.68-0.73) | 0.58 | 0.52 | 100 | 0.023 |
| Two-phase GA | 1.00 (1.00-1.00) | 1.00 (1.00-1.00) | 0.63 | 0.59 | 100 | 1.000 |
| Random-sign | 0.93 (0.91-0.96) | 0.98 (0.98-0.99) | 1.58 | 1.57 | 100 | 0.625 |
| SimBA | 1.00 (1.00-1.00) | 1.00 (1.00-1.00) | 1.01 | 0.98 | 100 | 1.000 |

## reproduction

54 of 54 compared notebook values are reproduced.
