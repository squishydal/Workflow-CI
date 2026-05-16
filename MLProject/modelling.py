"""
modelling.py
Melatih model Random Forest untuk Dreaddit stress detection.
Kompatibel dengan MLflow Project (menerima parameter via argparse).
"""

import argparse
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, log_loss,
    confusion_matrix, classification_report
)
import matplotlib.pyplot as plt
import seaborn as sns
import mlflow
import mlflow.sklearn
import dagshub

# ── Args ──────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument('--n_estimators',     type=int, default=100)
parser.add_argument('--max_depth',        type=int, default=10)
parser.add_argument('--min_samples_split',type=int, default=2)
args = parser.parse_args()

# ── DagsHub init ──────────────────────────────────────────────────────────────
dagshub.init(repo_owner='squishydal', repo_name='Submission', mlflow=True)

# ── Load data ─────────────────────────────────────────────────────────────────
train_df = pd.read_csv('dreaddit_preprocessing/dreaddit-train-preprocessed.csv')
test_df  = pd.read_csv('dreaddit_preprocessing/dreaddit-test-preprocessed.csv')

X_train = train_df.drop(columns=['label'])
y_train = train_df['label']
X_test  = test_df.drop(columns=['label'])
y_test  = test_df['label']

print(f"Train: {X_train.shape}, Test: {X_test.shape}")

# ── Train ─────────────────────────────────────────────────────────────────────
with mlflow.start_run(run_name="RandomForest_CI"):

    model = RandomForestClassifier(
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        min_samples_split=args.min_samples_split,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)

    y_pred      = model.predict(X_test)
    y_pred_prob = model.predict_proba(X_test)[:, 1]

    # ── Manual logging ────────────────────────────────────────────────────────
    mlflow.log_params({
        'n_estimators':      args.n_estimators,
        'max_depth':         args.max_depth,
        'min_samples_split': args.min_samples_split,
    })

    mlflow.log_metrics({
        'accuracy':  accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall':    recall_score(y_test, y_pred),
        'f1_score':  f1_score(y_test, y_pred),
        'roc_auc':   roc_auc_score(y_test, y_pred_prob),
        'log_loss':  log_loss(y_test, y_pred_prob),
    })

    # Artefak 1: confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Not Stress', 'Stress'],
                yticklabels=['Not Stress', 'Stress'], ax=ax)
    ax.set_title('Confusion Matrix')
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    plt.tight_layout()
    plt.savefig('confusion_matrix.png', dpi=100)
    mlflow.log_artifact('confusion_matrix.png')
    plt.close()

    # Artefak 2: feature importance
    importances = pd.Series(model.feature_importances_, index=X_train.columns)
    top20 = importances.sort_values(ascending=False).head(20)
    fig, ax = plt.subplots(figsize=(10, 6))
    top20.plot(kind='barh', ax=ax, color='steelblue')
    ax.set_title('Top 20 Feature Importances')
    ax.invert_yaxis()
    plt.tight_layout()
    plt.savefig('feature_importance.png', dpi=100)
    mlflow.log_artifact('feature_importance.png')
    plt.close()

    # Artefak 3: classification report
    report = classification_report(y_test, y_pred, target_names=['Not Stress', 'Stress'])
    with open('classification_report.txt', 'w') as f:
        f.write(report)
    mlflow.log_artifact('classification_report.txt')

    # Log model
    mlflow.sklearn.log_model(model, artifact_path='model')

    print("\nClassification Report:")
    print(report)
    print("Run selesai.")
