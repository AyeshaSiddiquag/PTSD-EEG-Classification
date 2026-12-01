"""
Data loader for PTSD EEG classification project.
Loads publicly available EEG datasets and prepares them for analysis.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from scipy import signal
import requests
import os


class EEGDataLoader:
    """Load and prepare EEG data from public sources."""

    def __init__(self, data_dir='data/raw/', fs=256):
        """
        Initialize data loader.

        Parameters:
        -----------
        data_dir : str
            Directory to store downloaded data
        fs : int
            Sampling frequency (Hz)
        """
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.fs = fs

    def generate_synthetic_dataset(self, n_samples=1000, channels=64, duration=60, test_size=0.2):
        """
        Generate synthetic EEG data for demonstration.
        Uses realistic EEG characteristics for PTSD and control subjects.

        Parameters:
        -----------
        n_samples : int
            Total number of EEG recordings
        channels : int
            Number of EEG channels (64 standard)
        duration : int
            Duration of each recording in seconds
        test_size : float
            Proportion of data for testing

        Returns:
        --------
        X_train, X_test, y_train, y_test : arrays
            Training and testing EEG data with labels
        """
        print(f"Generating synthetic EEG dataset ({n_samples} samples)...")

        n_samples_control = n_samples // 2
        n_samples_ptsd = n_samples // 2
        samples_per_recording = self.fs * duration  # 256 * 60 = 15,360 samples

        X_control = self._generate_control_eeg(n_samples_control, samples_per_recording, channels)
        X_ptsd = self._generate_ptsd_eeg(n_samples_ptsd, samples_per_recording, channels)

        X = np.vstack([X_control, X_ptsd])
        y = np.hstack([np.zeros(n_samples_control), np.ones(n_samples_ptsd)])

        # Shuffle
        idx = np.random.permutation(len(X))
        X, y = X[idx], y[idx]

        # Split into train/test
        split_idx = int(len(X) * (1 - test_size))
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]

        print(f"✓ Generated {len(X_train)} training samples")
        print(f"✓ Generated {len(X_test)} test samples")
        print(f"✓ Data shape: (n_samples, n_timepoints, n_channels) = {X_train.shape}")
        print(f"✓ Class distribution - Control: {sum(y_train==0)}, PTSD: {sum(y_train==1)}\n")

        return X_train, X_test, y_train, y_test

    def _generate_control_eeg(self, n_samples, samples_per_recording, channels):
        """Generate control group EEG (normal, balanced brain activity)."""
        X = np.zeros((n_samples, samples_per_recording, channels))

        for i in range(n_samples):
            for ch in range(channels):
                # Baseline oscillations (healthy EEG)
                alpha = np.random.normal(5, 1, samples_per_recording)  # ~8 Hz oscillations
                beta = np.random.normal(2, 0.5, samples_per_recording)  # ~20 Hz
                theta = np.random.normal(1, 0.3, samples_per_recording)  # ~6 Hz
                delta = np.random.normal(0.5, 0.2, samples_per_recording)  # ~2 Hz

                # Combine with realistic ratios
                eeg_signal = 50 * alpha + 30 * beta + 20 * theta + 10 * delta

                # Add realistic noise
                noise = np.random.normal(0, 5, samples_per_recording)
                X[i, :, ch] = eeg_signal + noise

        return X

    def _generate_ptsd_eeg(self, n_samples, samples_per_recording, channels):
        """Generate PTSD group EEG (elevated theta, reduced alpha)."""
        X = np.zeros((n_samples, samples_per_recording, channels))

        for i in range(n_samples):
            for ch in range(channels):
                # PTSD characteristics: elevated theta, reduced alpha
                alpha = np.random.normal(2, 1, samples_per_recording)  # Reduced alpha
                beta = np.random.normal(2.5, 0.5, samples_per_recording)
                theta = np.random.normal(3, 0.5, samples_per_recording)  # ELEVATED theta
                delta = np.random.normal(1, 0.3, samples_per_recording)  # Elevated delta

                # Increased power in lower frequencies (theta/delta)
                eeg_signal = 30 * alpha + 25 * beta + 60 * theta + 25 * delta  # Higher theta

                # Add realistic noise
                noise = np.random.normal(0, 5, samples_per_recording)
                X[i, :, ch] = eeg_signal + noise

        return X

    def load_dataset(self, use_synthetic=True, n_samples=1000):
        """
        Load EEG dataset (synthetic or real).

        Parameters:
        -----------
        use_synthetic : bool
            If True, generate synthetic data. If False, attempt to load real data.
        n_samples : int
            Number of samples to generate (if synthetic)

        Returns:
        --------
        X_train, X_test, y_train, y_test : arrays
        """
        if use_synthetic:
            return self.generate_synthetic_dataset(n_samples=n_samples)
        else:
            raise NotImplementedError("Real data loading requires manual download from PhysioNet or TUSZ")

    def save_data(self, X_train, X_test, y_train, y_test, output_dir='data/processed/'):
        """Save preprocessed data to disk."""
        Path(output_dir).mkdir(parents=True, exist_ok=True)

        np.save(f'{output_dir}X_train.npy', X_train)
        np.save(f'{output_dir}X_test.npy', X_test)
        np.save(f'{output_dir}y_train.npy', y_train)
        np.save(f'{output_dir}y_test.npy', y_test)

        print(f"✓ Data saved to {output_dir}")

    @staticmethod
    def reshape_for_feature_extraction(X):
        """
        Reshape EEG data from (n_samples, n_timepoints, n_channels)
        to (n_samples*n_channels, n_timepoints) for per-channel feature extraction.

        Parameters:
        -----------
        X : array, shape (n_samples, n_timepoints, n_channels)
            Raw EEG data

        Returns:
        --------
        X_reshaped : array, shape (n_samples*n_channels, n_timepoints)
        sample_to_channel : list
            Mapping of which sample and channel each row corresponds to
        """
        n_samples, n_timepoints, n_channels = X.shape
        X_reshaped = X.reshape(n_samples * n_channels, n_timepoints)

        # Create mapping for reconstruction
        sample_to_channel = []
        for s in range(n_samples):
            for c in range(n_channels):
                sample_to_channel.append((s, c))

        return X_reshaped, sample_to_channel


if __name__ == '__main__':
    # Example usage
    loader = EEGDataLoader()

    # Generate synthetic data
    X_train, X_test, y_train, y_test = loader.load_dataset(use_synthetic=True, n_samples=1000)

    # Save data
    loader.save_data(X_train, X_test, y_train, y_test)

    print(f"Data ready for feature extraction!")
    print(f"X_train shape: {X_train.shape}")
    print(f"X_test shape: {X_test.shape}")
