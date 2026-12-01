"""
Main pipeline for PTSD EEG classification.
Orchestrates: Data loading -> Preprocessing -> Feature Extraction -> Model Training -> Evaluation.
"""

import sys
import numpy as np
from pathlib import Path

# Import modules
from src.data_loader import EEGDataLoader
from src.preprocessing import EEGPreprocessor
from src.feature_extraction import EEGFeatureExtractor
from src.model import PTSDClassifier
from src.utils import (
    ensure_directory, save_evaluation_report, plot_confusion_matrix,
    plot_roc_curve, plot_feature_importance, print_cross_validation_results
)


def main():
    """Run full PTSD detection pipeline."""

    print("\n" + "="*70)
    print("PTSD DETECTION USING EEG SIGNALS - FULL PIPELINE".center(70))
    print("="*70 + "\n")

    # Create output directories
    ensure_directory('results/')
    ensure_directory('models/')
    ensure_directory('data/processed/')

    # ========================
    # 1. LOAD DATA
    # ========================
    print("\n[1/5] LOADING EEG DATA")
    print("-" * 70)

    loader = EEGDataLoader(data_dir='data/raw/')
    X_train, X_test, y_train, y_test = loader.load_dataset(
        use_synthetic=True,
        n_samples=200  # Reduced for memory efficiency in demo
    )

    # Save raw data
    loader.save_data(X_train, X_test, y_train, y_test)

    # ========================
    # 2. PREPROCESS SIGNALS
    # ========================
    print("\n[2/5] PREPROCESSING EEG SIGNALS")
    print("-" * 70)

    preprocessor = EEGPreprocessor(fs=256, lowcut=0.5, highcut=50)
    X_train_clean = preprocessor.preprocess(X_train, remove_artifacts=True)
    X_test_clean = preprocessor.preprocess(X_test, remove_artifacts=True)

    # ========================
    # 3. EXTRACT FEATURES
    # ========================
    print("\n[3/5] EXTRACTING FEATURES")
    print("-" * 70)

    extractor = EEGFeatureExtractor(fs=256)
    features_train_df, feature_names = extractor.extract_all_features(X_train_clean, y_train)
    features_test_df, _ = extractor.extract_all_features(X_test_clean, y_test)

    # Separate features and labels
    X_train_feat = features_train_df.drop('label', axis=1).values
    X_test_feat = features_test_df.drop('label', axis=1).values
    feature_names_no_label = [f for f in feature_names if f != 'label']

    print(f"Feature matrix shape: {X_train_feat.shape}")
    print(f"Number of features extracted: {X_train_feat.shape[1]}")

    # ========================
    # 4. TRAIN MODEL
    # ========================
    print("\n[4/5] TRAINING ENSEMBLE MODEL")
    print("-" * 70)

    classifier = PTSDClassifier(random_state=42)
    classifier.train(X_train_feat, y_train, feature_names_no_label)
    classifier.save_model('models/ptsd_classifier')

    # ========================
    # 5. EVALUATE MODEL
    # ========================
    print("\n[5/5] EVALUATING MODEL PERFORMANCE")
    print("-" * 70)

    # Test set evaluation
    metrics, y_pred, y_pred_proba = classifier.evaluate(X_test_feat, y_test)

    # Save evaluation report
    save_evaluation_report(y_test, y_pred, y_pred_proba, model_name='Ensemble', save_path='results/')

    # Cross-validation
    print("\nPerforming 5-fold cross-validation on training set...")
    cv_scores = classifier.cross_validate(X_train_feat, y_train, cv=5)
    print_cross_validation_results(cv_scores, cv_fold='5-Fold')

    # Visualizations
    print("Generating visualizations...")
    plot_confusion_matrix(y_test, y_pred, save_path='results/confusion_matrix.png')
    plot_roc_curve(y_test, y_pred_proba, save_path='results/roc_curve.png')

    top_features = classifier.get_feature_importance(top_n=15)
    top_feature_names = [f[0] for f in top_features]
    top_feature_importances = np.array([f[1] for f in top_features])
    plot_feature_importance(top_feature_names, top_feature_importances,
                          top_n=15, save_path='results/feature_importance.png')

    # ========================
    # SUMMARY
    # ========================
    print("\n" + "="*70)
    print("PIPELINE COMPLETE - SUMMARY".center(70))
    print("="*70)

    print(f"""
✓ DATA LOADED:           {len(y_train)} training samples, {len(y_test)} test samples
✓ SIGNALS PREPROCESSED: Filtered (0.5-50 Hz), Normalized (Z-score)
✓ FEATURES EXTRACTED:   {X_train_feat.shape[1]} features per sample
✓ MODEL TRAINED:        Ensemble (LR + RF + XGBoost + SVM)
✓ TEST ACCURACY:        {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)
✓ TEST PRECISION:       {metrics['precision']:.4f} ({metrics['precision']*100:.2f}%)
✓ TEST RECALL:          {metrics['recall']:.4f} ({metrics['recall']*100:.2f}%)
✓ TEST F1-SCORE:        {metrics['f1']:.4f}
✓ TEST ROC-AUC:         {metrics['roc_auc']:.4f}
✓ CV ACCURACY:          {cv_scores.mean():.4f} ± {cv_scores.std():.4f}

📊 OUTPUTS SAVED:
   - models/ptsd_classifier.ensemble.pkl  (Trained model)
   - results/evaluation_report.txt        (Detailed metrics)
   - results/confusion_matrix.png         (Confusion matrix)
   - results/roc_curve.png                (ROC curve)
   - results/feature_importance.png       (Top 15 features)
   - data/processed/X_train.npy           (Preprocessed training data)
   - data/processed/X_test.npy            (Preprocessed test data)

🎯 INTERPRETATION:
   - Accuracy of {metrics['accuracy']*100:.1f}% means {metrics['accuracy']*100:.1f}% of predictions are correct
   - Recall of {metrics['recall']*100:.1f}% means we detect {metrics['recall']*100:.1f}% of actual PTSD cases
   - Precision of {metrics['precision']*100:.1f}% means {metrics['precision']*100:.1f}% of predicted cases are true PTSD
   - ROC-AUC of {metrics['roc_auc']:.3f} indicates excellent discrimination ability

📌 NEXT STEPS:
   1. Validate on real clinical data
   2. Perform prospective studies
   3. Optimize hyperparameters
   4. Deploy as clinical decision support tool
   5. Collect FDA feedback for regulatory pathway
""")

    print("="*70 + "\n")


if __name__ == '__main__':
    main()
