# Classic Machine Learning Models

Part of the fourth computer assignment of the Artificial Intelligence course at the University of Tehran (Spring 2026).

Four small classification problems on tabular data. Two of the models are written from scratch with NumPy,
the others use scikit-learn.

## What is implemented

1. **Spam detection** (`daneshchat_logs.csv`): a decision tree written from scratch (entropy and information
   gain, `max_depth`, `min_samples_split`, `min_samples_leaf`), compared with Gaussian Naive Bayes and a
   Random Forest tuned with `GridSearchCV`.
2. **Student burnout** (`student_burnout.csv`): multiclass softmax regression written from scratch with
   gradient descent, compared with scikit-learn's `LogisticRegression`, plus macro F1 for the imbalanced classes.
3. **Trekking route safety** (`trekking_expedition.csv`): preprocessing without data leakage (encoder and scaler
   fitted on the training split only) and a decision tree, with and without an engineered
   `environmental_danger` feature.
4. **Music genre recommender** (`student_music_taste.csv`): KNN with one-hot encoded features and the effect
   of `k` on train and validation accuracy.

The answers to the assignment questions are written at the end of the notebook.

## Results

| Problem | Model | Accuracy | F1 |
|---|---|---|---|
| Spam detection | Decision tree (from scratch) | 0.688 | 0.518 |
| Spam detection | Naive Bayes | 0.682 | 0.489 |
| Spam detection | Random Forest (`max_depth=7`) | 0.690 | 0.530 |
| Student burnout | Softmax regression (from scratch) | 0.820 | 0.746 (macro) |
| Student burnout | scikit-learn `LogisticRegression` | 0.810 | |
| Trekking safety | Decision tree | 0.853 | 0.892 |
| Trekking safety | Decision tree + `environmental_danger` | 0.865 | 0.898 |
| Music genre | KNN (`k=5`) | 0.715 | 0.714 (macro) |

With the engineered feature, the tree splits on `environmental_danger` first and sends every route above a
threshold to "Not Safe":

![Decision tree for trekking safety](images/decision_tree.png)

## How to run

```bash
pip install -r requirements.txt
jupyter notebook classic_ml.ipynb
```

Run the cells in order. The whole notebook runs in a few seconds.

## Files

- `classic_ml.ipynb`: all four parts and the answers to the questions
- `Data/`: the four CSV datasets
- `images/`: plots used in this README

## License

MIT, see `LICENSE`. It covers the code only, not the datasets in `Data/`.
