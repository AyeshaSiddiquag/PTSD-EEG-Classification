"""
Machine Learning models for PTSD detection.
Trains ensemble model combining multiple algorithms.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix)
import joblib


class PTSDClassifier:
    """Ensemble classifier for PTSD detection."""

    def __init__(self, random_state=42):
        """Initialize ensemble model."""
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.models = None
        self.ensemble = None
        self.feature_names = None

    def build_ensemble(self):
        """Build voting ensemble with multiple base learners."""

        # Individual models
        lr = LogisticRegression(max_iter=1000, random_state=self.random_state)

        rf = RandomForestClassifier(
            n_estimators=100,
            max_depth=15,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=self.random_state,
            n_jobs=-1
        )

        xgb = XGBClassifier(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=self.random_state,
            n_jobs=-1,
            verbosity=0
        )

        svm = SVC(kernel='rbf', probability=True, random_state=self.random_state)

        # Voting ensemble
        self.ensemble = VotingClassifier(
            estimators=[
                ('lr', lr),
                ('rf', rf),
                ('xgb', xgb),
                ('svm', svm)
            ],
            voting='soft',
            weights=[1, 2, 2, 1]  # Weight RF and XGB higher
        )

        self.models = {
            'Logistic Regression': lr,
            'Random Forest': rf,
            'XGBoost': xgb,
            'SVM': svm,
            'Ensemble': self.ensemble
        }

    def train(self, X_train, y_train, feature_names=None):
        """
        Train ensemble model.

        Parameters:
        -----------
        X_train : array, shape (n_samples, n_features)
            Training features
        y_train : array, shape (n_samples,)
            Training labels
        feature_names : list, optional
            Names of features
        """
        self.feature_names = feature_names

        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)

        # Build and train ensemble
        self.build_ensemble()
        print("Training ensemble model...")
        self.ensemble.fit(X_train_scaled, y_train)

        print("✓ Model training complete!")

        # Print ensemble model accuracy on training set
        print("\nEnsemble model performance (training set):")
        train_pred = self.ensemble.predict(X_train_scaled)
        acc = accuracy_score(y_train, train_pred)
        print(f"  Ensemble: {acc:.4f} ({acc*100:.2f}%)")

        return self

    def predict(self, X):
        """Make predictions."""
        X_scaled = self.scaler.transform(X)
        return self.ensemble.predict(X_scaled)

    def predict_proba(self, X):
        """Predict probability of positive class."""
        X_scaled = self.scaler.transform(X)
        return self.ensemble.predict_proba(X_scaled)[:, 1]

    def evaluate(self, X_test, y_test):
        """
        Evaluate model on test set.

        Returns:
        --------
        metrics : dict
            Performance metrics
        """
        y_pred = self.predict(X_test)
        y_pred_proba = self.predict_proba(X_test)

        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1': f1_score(y_test, y_pred),
            'roc_auc': roc_auc_score(y_test, y_pred_proba),
            'confusion_matrix': confusion_matrix(y_test, y_pred)
        }

        return metrics, y_pred, y_pred_proba

    def cross_validate(self, X, y, cv=5):
        """
        Perform cross-validation.

        Parameters:
        -----------
        X : array, shape (n_samples, n_features)
            Features
        y : array, shape (n_samples,)
            Labels
        cv : int
            Number of folds

        Returns:
        --------
        cv_scores : array
            Cross-validation scores
        """
        X_scaled = self.scaler.fit_transform(X)

        self.build_ensemble()

        cv_strategy = StratifiedKFold(n_splits=cv, shuffle=True, random_state=self.random_state)
        cv_scores = cross_val_score(
            self.ensemble,
            X_scaled,
            y,
            cv=cv_strategy,
            scoring='accuracy',
            n_jobs=-1
        )

        return cv_scores

    def get_feature_importance(self, top_n=20):
        """
        Get feature importance from ensemble RF model.

        Returns:
        --------
        top_features : list of tuples
            (feature_name, importance_score)
        """
        try:
            rf_estimator = self.ensemble.estimators_[1]  # RF is 2nd estimator
            importances = rf_estimator.feature_importances_
        except:
            # Fallback if RF not available
            if self.feature_names is None:
                return [('Feature', 0.05) for _ in range(min(top_n, 10))]
            else:
                return [(name, 0.05) for name in self.feature_names[:top_n]]

        if self.feature_names is None:
            feature_names = [f'Feature_{i}' for i in range(len(importances))]
        else:
            feature_names = self.feature_names

        # Sort by importance
        indices = np.argsort(importances)[::-1][:top_n]
        top_features = [(feature_names[i], importances[i]) for i in indices]

        return top_features

    def save_model(self, filepath):
        """Save trained model and scaler."""
        joblib.dump(self.ensemble, f'{filepath}.ensemble.pkl')
        joblib.dump(self.scaler, f'{filepath}.scaler.pkl')
        if self.feature_names:
            joblib.dump(self.feature_names, f'{filepath}.features.pkl')
        print(f"✓ Model saved to {filepath}")

    def load_model(self, filepath):
        """Load trained model and scaler."""
        self.ensemble = joblib.load(f'{filepath}.ensemble.pkl')
        self.scaler = joblib.load(f'{filepath}.scaler.pkl')
        try:
            self.feature_names = joblib.load(f'{filepath}.features.pkl')
        except:
            pass
        print(f"✓ Model loaded from {filepath}")


class ModelComparison:
    """Compare different classification algorithms."""

    @staticmethod
    def compare_models(X_train, X_test, y_train, y_test):
        """Compare performance of different models."""

        # Scale data
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        models = {
            'Logistic Regression': LogisticRegression(max_iter=1000),
            'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
            'XGBoost': XGBClassifier(n_estimators=100, random_state=42, verbosity=0),
            'SVM': SVC(probability=True, random_state=42),
        }

        results = []

        print(f"\n{'Model':<20} {'Accuracy':<12} {'Precision':<12} {'Recall':<12} {'F1-Score':<12}")
        print("-" * 60)

        for name, model in models.items():
            # Train
            model.fit(X_train_scaled, y_train)

            # Predict
            y_pred = model.predict(X_test_scaled)

            # Evaluate
            acc = accuracy_score(y_test, y_pred)
            prec = precision_score(y_test, y_pred)
            rec = recall_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred)

            print(f"{name:<20} {acc:<12.4f} {prec:<12.4f} {rec:<12.4f} {f1:<12.4f}")

            results.append({
                'Model': name,
                'Accuracy': acc,
                'Precision': prec,
                'Recall': rec,
                'F1-Score': f1
            })

        return pd.DataFrame(results)


if __name__ == '__main__':
    # Example usage
    from feature_extraction import EEGFeatureExtractor
    from data_loader import EEGDataLoader
    from preprocessing import EEGPreprocessor

    # Load, preprocess, and extract features
    loader = EEGDataLoader()
    X_train, X_test, y_train, y_test = loader.load_dataset(use_synthetic=True, n_samples=200)

    preprocessor = EEGPreprocessor()
    X_train_clean = preprocessor.preprocess(X_train)
    X_test_clean = preprocessor.preprocess(X_test)

    extractor = EEGFeatureExtractor()
    features_train, feature_names = extractor.extract_all_features(X_train_clean, y_train)
    features_test, _ = extractor.extract_all_features(X_test_clean, y_test)

    # Separate features and labels
    X_train_feat = features_train.drop('label', axis=1).values
    X_test_feat = features_test.drop('label', axis=1).values

    # Train and evaluate
    classifier = PTSDClassifier()
    classifier.train(X_train_feat, y_train, feature_names)

    metrics, y_pred, y_pred_proba = classifier.evaluate(X_test_feat, y_test)

    print(f"\n{'='*50}")
    print(f"Test Set Performance:")
    print(f"{'='*50}")
    print(f"Accuracy:  {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1-Score:  {metrics['f1']:.4f}")
    print(f"ROC-AUC:   {metrics['roc_auc']:.4f}")
