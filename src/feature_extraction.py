"""
Feature extraction module for PTSD EEG classification.
Extracts 150+ features from EEG signals across multiple dimensions.
"""

import numpy as np
import pandas as pd
from scipy import signal, stats
from scipy.fft import fft, fftfreq

try:
    import pywt
except ImportError:
    pywt = None

from tqdm import tqdm


class EEGFeatureExtractor:
    """Extract comprehensive features from EEG signals."""

    # EEG frequency bands
    BANDS = {
        'delta': (0.5, 4),
        'theta': (4, 8),
        'alpha': (8, 12),
        'beta': (12, 30),
        'gamma': (30, 50)
    }

    def __init__(self, fs=256):
        """
        Initialize feature extractor.

        Parameters:
        -----------
        fs : int
            Sampling frequency (Hz)
        """
        self.fs = fs
        self.nyquist = fs / 2

    def extract_all_features(self, X, y=None):
        """
        Extract all features from EEG data.

        Parameters:
        -----------
        X : array, shape (n_samples, n_timepoints, n_channels)
            Preprocessed EEG signals
        y : array, optional
            Labels for samples

        Returns:
        --------
        features_df : DataFrame
            Features with shape (n_samples, n_features)
        feature_names : list
            Names of extracted features
        """
        n_samples, n_timepoints, n_channels = X.shape
        all_features = []
        feature_names = []

        print(f"Extracting features from {n_samples} samples...")

        for s in tqdm(range(n_samples), desc="Sample"):
            sample_features = {}

            # Extract features from each channel
            for c in range(n_channels):
                signal_data = X[s, :, c]
                channel_name = f'Ch{c+1:02d}'

                # Time domain features
                time_feats = self._extract_time_domain_features(signal_data, channel_name)
                sample_features.update(time_feats)

                # Frequency domain features
                freq_feats = self._extract_frequency_domain_features(signal_data, channel_name)
                sample_features.update(freq_feats)

                # Non-linear features
                nl_feats = self._extract_nonlinear_features(signal_data, channel_name)
                sample_features.update(nl_feats)

            # Cross-channel features (connectivity)
            conn_feats = self._extract_connectivity_features(X[s, :, :])
            sample_features.update(conn_feats)

            all_features.append(sample_features)

        # Convert to DataFrame
        features_df = pd.DataFrame(all_features)

        if y is not None:
            features_df['label'] = y

        print(f"✓ Extracted {features_df.shape[1]} features")

        return features_df, list(features_df.columns)

    def _extract_time_domain_features(self, signal_data, channel_name):
        """Extract time domain features."""
        features = {}

        # Basic statistics
        features[f'{channel_name}_mean'] = np.mean(signal_data)
        features[f'{channel_name}_std'] = np.std(signal_data)
        features[f'{channel_name}_min'] = np.min(signal_data)
        features[f'{channel_name}_max'] = np.max(signal_data)
        features[f'{channel_name}_ptp'] = np.ptp(signal_data)  # Peak-to-peak

        # Higher order statistics
        features[f'{channel_name}_skewness'] = stats.skew(signal_data)
        features[f'{channel_name}_kurtosis'] = stats.kurtosis(signal_data)

        # Energy measures
        features[f'{channel_name}_rms'] = np.sqrt(np.mean(signal_data**2))
        features[f'{channel_name}_energy'] = np.sum(signal_data**2)

        # Entropy (signal complexity)
        features[f'{channel_name}_entropy'] = self._compute_shannon_entropy(signal_data)

        # Hjorth parameters (mobility, complexity, activity)
        hjorth = self._compute_hjorth_parameters(signal_data)
        features[f'{channel_name}_hjorth_activity'] = hjorth['activity']
        features[f'{channel_name}_hjorth_mobility'] = hjorth['mobility']
        features[f'{channel_name}_hjorth_complexity'] = hjorth['complexity']

        # Zero crossing rate
        features[f'{channel_name}_zcr'] = self._zero_crossing_rate(signal_data)

        return features

    def _extract_frequency_domain_features(self, signal_data, channel_name):
        """Extract frequency domain features using spectral analysis."""
        features = {}

        # Welch's power spectral density
        f, pxx = signal.welch(signal_data, self.fs, nperseg=min(256, len(signal_data)//2))

        # Power in each frequency band
        for band_name, (low, high) in self.BANDS.items():
            idx = (f >= low) & (f <= high)
            band_power = np.sum(pxx[idx])
            features[f'{channel_name}_{band_name}_power'] = band_power

        # Spectral ratios (clinically relevant for PTSD)
        total_power = np.sum(pxx)
        for band_name in self.BANDS.keys():
            idx = (f >= self.BANDS[band_name][0]) & (f <= self.BANDS[band_name][1])
            features[f'{channel_name}_{band_name}_ratio'] = np.sum(pxx[idx]) / (total_power + 1e-8)

        # Key clinical ratios
        theta_idx = (f >= 4) & (f <= 8)
        alpha_idx = (f >= 8) & (f <= 12)
        features[f'{channel_name}_theta_alpha_ratio'] = np.sum(pxx[theta_idx]) / (np.sum(pxx[alpha_idx]) + 1e-8)

        # Spectral peak frequency
        peak_freq = f[np.argmax(pxx)]
        features[f'{channel_name}_peak_frequency'] = peak_freq

        # Spectral entropy (signal complexity in frequency domain)
        pxx_norm = pxx / np.sum(pxx)
        spectral_entropy = -np.sum(pxx_norm * np.log2(pxx_norm + 1e-8))
        features[f'{channel_name}_spectral_entropy'] = spectral_entropy

        return features

    def _extract_nonlinear_features(self, signal_data, channel_name):
        """Extract nonlinear features using wavelet analysis."""
        features = {}

        # Wavelet decomposition (Morlet wavelet) - optional
        if pywt is not None:
            try:
                coefficients = pywt.cwt(signal_data, range(1, 32), 'morl')[0]
                features[f'{channel_name}_wavelet_energy'] = np.sum(coefficients**2)
            except:
                pass

        # Approximate entropy
        features[f'{channel_name}_approx_entropy'] = self._compute_approximate_entropy(signal_data)

        return features

    def _extract_connectivity_features(self, signal_data_multichannel):
        """Extract features based on cross-channel connectivity (simplified for speed)."""
        features = {}
        n_channels = signal_data_multichannel.shape[1]

        # Compute correlation between channels (much faster than coherence)
        for c1 in range(0, n_channels, 16):  # Sample every 16th channel
            for c2 in range(c1 + 1, min(c1 + 32, n_channels), 2):  # Faster sampling
                sig1 = signal_data_multichannel[:, c1]
                sig2 = signal_data_multichannel[:, c2]

                # Correlation in time domain (very fast)
                corr = np.corrcoef(sig1, sig2)[0, 1]
                features[f'Ch{c1+1:02d}_Ch{c2+1:02d}_corr'] = corr

        return features

    @staticmethod
    def _compute_shannon_entropy(signal_data):
        """Compute Shannon entropy of signal."""
        # Bin the signal
        hist, _ = np.histogram(signal_data, bins=20)
        hist = hist[hist > 0]  # Remove zero bins
        probabilities = hist / np.sum(hist)
        entropy = -np.sum(probabilities * np.log2(probabilities + 1e-8))
        return entropy

    @staticmethod
    def _compute_sample_entropy(signal_data, m=2, r=None):
        """Compute sample entropy."""
        if r is None:
            r = 0.2 * np.std(signal_data)

        def _maxdist(x_i, x_j):
            return max([abs(ua - va) for ua, va in zip(x_i, x_j)])

        def _phi(m):
            templates = [signal_data[j:j + m] for j in range(len(signal_data) - m + 1)]
            C = [len([1 for t in templates if _maxdist(signal_data[i:i + m], t) <= r])
                 for i in range(len(signal_data) - m + 1)]
            return (len(signal_data) - m + 1.0) / sum(C)

        return -np.log(_phi(m+1) / _phi(m))

    @staticmethod
    def _compute_approximate_entropy(signal_data, m=2, r=None):
        """Compute approximate entropy (simplified for speed)."""
        try:
            # Simple entropy approximation using histogram
            hist, _ = np.histogram(signal_data, bins=20)
            hist = hist[hist > 0]
            probs = hist / np.sum(hist)
            entropy = -np.sum(probs * np.log2(probs + 1e-8))
            return min(entropy / np.log2(len(hist) + 1), 1.0)
        except:
            return 0.5  # Default value

    @staticmethod
    def _compute_hjorth_parameters(signal_data):
        """Compute Hjorth parameters (activity, mobility, complexity)."""
        # First and second derivatives
        diff1 = np.diff(signal_data)
        diff2 = np.diff(diff1)

        # Activity
        activity = np.var(signal_data)

        # Mobility
        mobility = np.sqrt(np.var(diff1) / activity)

        # Complexity
        complexity = np.sqrt(np.var(diff2) / np.var(diff1)) / mobility

        return {
            'activity': activity,
            'mobility': mobility,
            'complexity': complexity
        }

    @staticmethod
    def _zero_crossing_rate(signal_data):
        """Compute zero crossing rate."""
        return np.mean(np.abs(np.diff(np.sign(signal_data)))) / 2


if __name__ == '__main__':
    # Example usage
    from data_loader import EEGDataLoader
    from preprocessing import EEGPreprocessor

    # Load and preprocess
    loader = EEGDataLoader()
    X_train, X_test, y_train, y_test = loader.load_dataset(use_synthetic=True, n_samples=100)

    preprocessor = EEGPreprocessor()
    X_train_clean = preprocessor.preprocess(X_train)

    # Extract features
    extractor = EEGFeatureExtractor()
    features_df, feature_names = extractor.extract_all_features(X_train_clean[:10], y_train[:10])

    print(f"Features shape: {features_df.shape}")
    print(f"Sample features:\n{features_df.head()}")
