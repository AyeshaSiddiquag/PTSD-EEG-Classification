"""
EEG signal preprocessing module.
Handles filtering, artifact removal, and normalization.
"""

import numpy as np
from scipy import signal
from scipy.fft import fft, fftfreq


class EEGPreprocessor:
    """Preprocess raw EEG signals."""

    def __init__(self, fs=256, lowcut=0.5, highcut=50):
        """
        Initialize preprocessor.

        Parameters:
        -----------
        fs : int
            Sampling frequency (Hz)
        lowcut : float
            Low cutoff frequency for bandpass filter (Hz)
        highcut : float
            High cutoff frequency for bandpass filter (Hz)
        """
        self.fs = fs
        self.lowcut = lowcut
        self.highcut = highcut
        self.nyquist = fs / 2

    def preprocess(self, X, remove_artifacts=True):
        """
        Full preprocessing pipeline.

        Parameters:
        -----------
        X : array, shape (n_samples, n_timepoints, n_channels)
            Raw EEG data
        remove_artifacts : bool
            Whether to apply artifact removal

        Returns:
        --------
        X_clean : array, same shape as input
            Preprocessed EEG data
        """
        print("Starting EEG preprocessing pipeline...")

        # Step 1: Bandpass filtering
        print("  1. Applying bandpass filter (0.5-50 Hz)...")
        X_filtered = self._bandpass_filter(X)

        # Step 2: Artifact removal (optional)
        if remove_artifacts:
            print("  2. Detecting and removing artifacts...")
            X_clean = self._remove_line_noise(X_filtered)
        else:
            X_clean = X_filtered

        # Step 3: Normalization
        print("  3. Normalizing signals (z-score)...")
        X_normalized = self._normalize_signals(X_clean)

        print("✓ Preprocessing complete!\n")
        return X_normalized

    def _bandpass_filter(self, X):
        """Apply bandpass Butterworth filter to remove noise."""
        # Design filter
        low = self.lowcut / self.nyquist
        high = self.highcut / self.nyquist

        b, a = signal.butter(4, [low, high], btype='band')

        # Apply filter to each channel
        X_filtered = np.zeros_like(X)
        for s in range(X.shape[0]):
            for c in range(X.shape[2]):
                X_filtered[s, :, c] = signal.filtfilt(b, a, X[s, :, c])

        return X_filtered

    def _remove_line_noise(self, X, notch_freq=50):
        """Remove 50 Hz line noise using notch filter."""
        # Design notch filter
        Q = 30  # Quality factor
        w0 = notch_freq / self.nyquist
        b, a = signal.iirnotch(w0, Q)

        X_clean = np.zeros_like(X)
        for s in range(X.shape[0]):
            for c in range(X.shape[2]):
                X_clean[s, :, c] = signal.filtfilt(b, a, X[s, :, c])

        return X_clean

    def _normalize_signals(self, X):
        """Z-score normalize each channel independently."""
        X_norm = np.zeros_like(X)
        for s in range(X.shape[0]):
            for c in range(X.shape[2]):
                mean = np.mean(X[s, :, c])
                std = np.std(X[s, :, c])
                X_norm[s, :, c] = (X[s, :, c] - mean) / (std + 1e-8)
        return X_norm

    @staticmethod
    def remove_outliers(X, threshold=3):
        """Remove outliers using z-score method."""
        X_clean = X.copy()
        for s in range(X.shape[0]):
            for c in range(X.shape[2]):
                z_scores = np.abs((X[s, :, c] - np.mean(X[s, :, c])) / np.std(X[s, :, c]))
                outliers = z_scores > threshold
                X_clean[s, outliers, c] = np.median(X[s, :, c])
        return X_clean


class SignalAnalyzer:
    """Analyze signal properties for quality checking."""

    @staticmethod
    def compute_power_spectrum(signal_data, fs=256):
        """Compute power spectral density using Welch's method."""
        f, pxx = signal.welch(signal_data, fs=fs, nperseg=min(256, len(signal_data)//2))
        return f, pxx

    @staticmethod
    def compute_band_power(signal_data, fs=256, band=(0.5, 50)):
        """Compute total power in a frequency band."""
        f, pxx = signal.welch(signal_data, fs=fs, nperseg=min(256, len(signal_data)//2))
        idx = (f >= band[0]) & (f <= band[1])
        return np.sum(pxx[idx])

    @staticmethod
    def compute_signal_quality(signal_data, threshold=100):
        """
        Assess signal quality.

        Returns:
        --------
        quality_score : float
            Quality score (0-1, 1 is best)
        is_artifact : bool
            Whether signal contains artifacts
        """
        # Check for excessive amplitude
        amplitude = np.max(np.abs(signal_data))
        amplitude_quality = max(0, 1 - (amplitude / threshold))

        # Check for flat signal (no variation)
        variance = np.var(signal_data)
        variance_quality = 1 if variance > 1e-6 else 0

        # Overall quality
        quality_score = (amplitude_quality + variance_quality) / 2
        is_artifact = quality_score < 0.5

        return quality_score, is_artifact


if __name__ == '__main__':
    # Example usage
    from data_loader import EEGDataLoader

    # Load synthetic data
    loader = EEGDataLoader()
    X_train, X_test, y_train, y_test = loader.load_dataset(use_synthetic=True, n_samples=100)

    # Preprocess
    preprocessor = EEGPreprocessor()
    X_train_clean = preprocessor.preprocess(X_train)
    X_test_clean = preprocessor.preprocess(X_test)

    print(f"Original shape: {X_train.shape}")
    print(f"Preprocessed shape: {X_train_clean.shape}")
    print(f"\nSignal ranges:")
    print(f"  Before: [{X_train.min():.2f}, {X_train.max():.2f}]")
    print(f"  After:  [{X_train_clean.min():.2f}, {X_train_clean.max():.2f}]")
