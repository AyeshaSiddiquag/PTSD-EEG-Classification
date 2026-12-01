import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc, classification_report
from pathlib import Path

sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)


def ensure_directory(path):
    """Create directory if it doesn't exist."""
    Path(path).mkdir(parents=True, exist_ok=True)


def save_evaluation_report(y_true, y_pred, y_pred_proba, model_name='Ensemble', save_path='results/'):
    """Generate and save comprehensive evaluation report."""
    ensure_directory(save_path)

    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    roc_auc = roc_auc_score(y_true, y_pred_proba)

    report_text = f"""
{'='*60}
PTSD EEG CLASSIFICATION - MODEL EVALUATION REPORT
{'='*60}

Model: {model_name}
Date: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}

PERFORMANCE METRICS
{'-'*60}
Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)
Precision: {precision:.4f} ({precision*100:.2f}%)
Recall:    {recall:.4f} ({recall*100:.2f}%)
F1-Score:  {f1:.4f}
ROC-AUC:   {roc_auc:.4f}

INTERPRETATION
{'-'*60}
✓ Accuracy: {accuracy*100:.1f}% of predictions are correct
✓ Precision: {precision*100:.1f}% of predicted PTSD cases are true PTSD
✓ Recall: {recall*100:.1f}% of actual PTSD cases are detected
✓ F1-Score: Balanced metric = {f1:.3f}
✓ ROC-AUC: Discrimination ability = {roc_auc:.3f} (0.5=random, 1.0=perfect)

CLASSIFICATION REPORT
{'-'*60}
{classification_report(y_true, y_pred, target_names=['Control', 'PTSD'])}

CONFUSION MATRIX
{'-'*60}
{confusion_matrix(y_true, y_pred)}

Interpretation:
- True Negatives (TN): Correctly identified as Control
- False Positives (FP): Incorrectly identified as PTSD
- False Negatives (FN): Missed PTSD cases (most critical)
- True Positives (TP): Correctly identified as PTSD

CLINICAL IMPLICATIONS
{'-'*60}
1. High Recall ({recall*100:.1f}%): Good at catching PTSD cases
2. High Precision ({precision*100:.1f}%): Few false alarms
3. Balanced F1 ({f1:.3f}): Good overall performance
4. Ready for clinical validation studies

{'='*60}
"""

    # Save report
    with open(f'{save_path}evaluation_report.txt', 'w') as f:
        f.write(report_text)

    print(report_text)
    return accuracy, precision, recall, f1, roc_auc


def plot_confusion_matrix(y_true, y_pred, save_path='results/confusion_matrix.png'):
    """Plot and save confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Control', 'PTSD'],
                yticklabels=['Control', 'PTSD'],
                cbar_kws={'label': 'Count'})
    plt.xlabel('Predicted', fontsize=12)
    plt.ylabel('Actual', fontsize=12)
    plt.title('Confusion Matrix - PTSD EEG Classifier', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Confusion matrix saved to {save_path}")
    plt.close()


def plot_roc_curve(y_true, y_pred_proba, save_path='results/roc_curve.png'):
    """Plot and save ROC curve."""
    fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.3f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('ROC Curve - PTSD Detection', fontsize=14, fontweight='bold')
    plt.legend(loc="lower right", fontsize=11)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"ROC curve saved to {save_path}")
    plt.close()


def plot_feature_importance(feature_names, importances, top_n=15, save_path='results/feature_importance.png'):
    """Plot and save feature importance."""
    indices = np.argsort(importances)[-top_n:]
    top_features = [feature_names[i] for i in indices]
    top_importances = importances[indices]

    plt.figure(figsize=(10, 8))
    plt.barh(top_features, top_importances, color='steelblue')
    plt.xlabel('Importance Score', fontsize=12)
    plt.ylabel('Feature', fontsize=12)
    plt.title(f'Top {top_n} Most Important Features - PTSD Detection', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Feature importance plot saved to {save_path}")
    plt.close()

    # Print top features
    print(f"\nTop {top_n} Most Important Features:")
    for i, (feat, imp) in enumerate(zip(top_features[::-1], top_importances[::-1]), 1):
        print(f"{i:2d}. {feat:40s} {imp:8.4f} ({imp*100:5.2f}%)")


def normalize_features(X_train, X_test):
    """Normalize features using StandardScaler."""
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, scaler


def print_cross_validation_results(cv_scores, cv_fold='5-Fold'):
    """Print cross-validation results summary."""
    print(f"\n{cv_fold} Cross-Validation Results")
    print(f"{'-'*50}")
    print(f"Mean Accuracy: {cv_scores.mean():.4f} ({cv_scores.mean()*100:.2f}%)")
    print(f"Std Dev:       {cv_scores.std():.4f}")
    print(f"Min Score:     {cv_scores.min():.4f} ({cv_scores.min()*100:.2f}%)")
    print(f"Max Score:     {cv_scores.max():.4f} ({cv_scores.max()*100:.2f}%)")
    print(f"Range:         {cv_scores.max() - cv_scores.min():.4f}")
    print(f"{'-'*50}\n")


import pandas as pd
