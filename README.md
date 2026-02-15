# sentiment_optimized_pipeline

Overview

This notebook implements a fully optimized sentiment-analysis pipeline built for Jupyter/Kaggle. It performs data loading and cleaning, TF–IDF feature extraction, optional chi² feature selection, randomized hyperparameter tuning for multiple classifiers (Logistic Regression, MultinomialNB, LinearSVC with calibration), and a stacking ensemble. The pipeline evaluates models on a stratified holdout set, tunes prediction thresholds, saves the best model and holdout predictions, and provides simple diagnostic plots and top n‑gram inspection.

Key features

Automatic detection of common text/label column names

Robust text cleaning with lemmatization and optional stopword removal

TF–IDF vectorization (unigrams + bigrams) with SelectKBest (chi²)

Randomized hyperparameter search with Stratified K‑Fold CV

Calibration for SVC to obtain probabilities

Stacking ensemble using top candidate models

Threshold tuning to maximize F1 on holdout

Saves: model (.pkl), holdout predictions (.csv), and summary metrics

Requirements

Python 3.8+ recommended

Main Python packages: numpy, pandas, scikit-learn, nltk, matplotlib, seaborn, joblib

NLTK corpora: punkt, wordnet, omw-1.4, stopwords (the notebook downloads them if missing)

Install example (pip):

pip install numpy pandas scikit-learn nltk matplotlib seaborn joblib
Quick usage

Place your dataset CSV in the notebook folder and set DATA_PATH (default: IMDB_Dataset.csv).

Adjust TEXT_COL_CANDIDATES / LABEL_COL_CANDIDATES if your column names differ.

Modify TEST_SIZE, N_JOBS, or RESULTS_DIR as needed.

Run the notebook cells top-to-bottom. On Kaggle, consider lowering n_iter to save time (default n_iter=12 in the notebook).

Outputs

sentiment_results/sentiment_best_model.pkl — serialized best model

sentiment_results/sentiment_holdout_predictions.csv — holdout texts, true labels, probs, preds

sentiment_results/summary_metrics.csv — summary of final metrics

Confusion matrix and PR curve visualized in the notebook

Tips & notes

For large datasets, reduce tfidf.max_features or lower select__k to speed up training.

Use a higher n_iter for RandomizedSearchCV locally if you have more compute.

If using non-binary labels, convert labels to binary before running the notebook.

LinearSVC is wrapped in CalibratedClassifierCV to obtain probabilities — this increases runtime.

Contact / Author

Author: Seshasai
