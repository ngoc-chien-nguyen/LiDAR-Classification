# Tree classification from LiDAR scans

First Prize, [HUTECH AI Challenge 2025](https://www.hutech.edu.vn/homepage/hoat-dong-sinh-vien/14623822-ai-challenge-2025-cac-ky-su-tuong-lai-trinh-lang-nhung-giai-phap-ai-cho-dia-ly-so). [Try to beat the model](https://ngoc-chien-nguyen.github.io) on the same test trees.

Each input is a LiDAR scan of one tree, stored as a `.las` point cloud. There are two tasks:

- **Two classes:** conifer (fir, pine, spruce) or broadleaf (alder, aspen, birch, tilia)
- **Seven classes:** the exact species

## Approach

1. Read each point cloud with `laspy` and drop points below 1 m.
2. Turn the cloud into a table row of features:
   - height distribution: mean, spread, deciles, cumulative ratios
   - shape: linearity, planarity and scatter from the covariance eigenvalues
   - crown: width, height, density and approximate volume
3. Tune the model with random search and 5-fold stratified cross-validation, using balanced class weights.
   - Two classes: Random Forest
   - Seven classes: multinomial logistic regression

## Results

Trained on 297 trees, tested on 97.

| Task | Model | Accuracy | Macro F1 |
|---|---|---:|---:|
| Two classes | Random Forest | 0.92 | 0.92 |
| Seven classes | Logistic regression | 0.77 | 0.72 |

Pine, spruce and fir are recognized well: 48 of 50 correct. Birch is the hardest species. Only 6 of 19 were right, and 12 were called aspen.

The seven-class result was reproduced in December 2026 with a newer scikit-learn: same accuracy, same per-class scores. No tree appears in both the training and test sets, but the test trees come from the same forests as the training trees. The score does not show how well the model works in a new forest.

## Limitations

- In the two-class notebook, the decision threshold (0.515) was chosen on the test set, so 0.92 is slightly optimistic.
- The seven-class notebook also shows 0.82 after tuning thresholds on the test set. The table uses 0.77, the result without that step.
- The slides I presented at the contest show 0.82 for seven classes, also with tuned thresholds, so that version differs from this one.
- The test set is small. Some species have only 4 to 10 test trees.

## Next steps

- Choose thresholds with cross-validation on the training set, then test once.
- Report results over several random seeds.

## Files

| File | Task |
|---|---|
| `LiDAR Classification Binary.ipynb` | Two classes |
| `LiDAR Classification Multiclass.ipynb` | Seven classes |

The notebooks were written for Kaggle and read data from `/kaggle/input/`. The competition data is not included in this repository.

Main libraries: `laspy`, `numpy`, `pandas`, `scipy`, `scikit-learn`, `matplotlib`.

## Data

[Individual trees in UAV LiDAR point clouds](https://www.kaggle.com/datasets/sentinel3734/uav-point-clouds-of-individual-trees) by Ivan D., CC BY-NC-SA 4.0. It has 394 trees, split by the competition into 297 for training and 97 for testing.
