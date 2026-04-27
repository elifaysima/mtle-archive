# -*- coding: utf-8 -*-
"""
Created on Thu Apr 23 22:26:07 2026

@author: Lenovo
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MTLE iEEG Quantium System - Gerçek veya sentetik iEEG kayıtları ile
"""
import numpy as np
import time
from scipy.signal import hilbert, butter, filtfilt
from scipy.stats import zscore

# ---------- iEEG Veri İşleme ----------
def bandpass_filter(data, low=1, high=40, fs=1000, order=4):
    nyq = 0.5 * fs
    lowcut = low / nyq
    highcut = high / nyq
    b, a = butter(order, [lowcut, highcut], btype='band')
    return filtfilt(b, a, data, axis=1)

def compute_plv_matrix(data, fs=1000, method='plv'):
    """Çok kanallı iEEG'den faz kilitleme matrisi hesaplar."""
    filtered = bandpass_filter(data, low=1, high=40, fs=fs)
    analytic = hilbert(filtered)
    phase = np.angle(analytic)
    n_ch = phase.shape[0]
    plv = np.zeros((n_ch, n_ch))
    for i in range(n_ch):
        for j in range(i+1, n_ch):
            delta = phase[i] - phase[j]
            plv[i, j] = np.abs(np.mean(np.exp(1j * delta)))
            plv[j, i] = plv[i, j]
    np.fill_diagonal(plv, 0)
    # normalize et
    plv = np.tanh(plv * 2 - 1)
    return plv

def generate_synthetic_ieeg(n_channels=25, n_samples=30000, fs=1000, pathological=False, seed=42):
    """Sentetik iEEG sinyali üretir. Patolojik ise hipokampus-amigdala aşırı senkronizasyonu ekler."""
    rng = np.random.default_rng(seed)
    t = np.arange(n_samples) / fs
    # Temel ritim + kanal spesifik gürültü
    base = np.sin(2 * np.pi * 10 * t)  # alfa ritmi
    data = np.zeros((n_channels, n_samples))
    for i in range(n_channels):
        delay = int(rng.uniform(0, 0.03) * fs)
        noise = rng.normal(0, 0.3, n_samples)
        data[i] = np.roll(base, delay) + noise
    if pathological:
        # Hipokampus (ilk 10 kanal) ile amigdala (son 5 kanal) arası yapay senkronizasyon
        sync_signal = np.sin(2 * np.pi * 8 * t) * 0.7
        for i in range(10):
            data[i] += sync_signal
        for i in range(20, 25):
            data[i] += sync_signal
    return data, fs

# ---------- Kuantum modüller (öncekiyle aynı) ----------
from qiskit.quantum_info import SparsePauliOp
from qiskit_algorithms import VQE
from qiskit_algorithms.optimizers import COBYLA
from qiskit.circuit.library import TwoLocal
from qiskit.primitives import StatevectorEstimator, StatevectorSampler
import pennylane as qml
from pennylane import numpy as pnp

# Kalan tüm fonksiyonlar: build_ising_hamiltonian, run_vqe, born_machine, 
# sample_activation_distribution, extract_features_from_samples, create_dataset,
# compare_classifiers, extract_mri_features_synthetic, create_mri_dataset
# (önceki mtle_temiz.py dosyasındaki gibi, aynen eklenecek)

# ---------- Ana Akış ----------
if __name__ == "__main__":
    print("🚀 iEEG Tabanlı MTLE Kuantum Sistemi")
    # Sağlıklı iEEG
    ieeg_h, fs = generate_synthetic_ieeg(pathological=False)
    W_h = compute_plv_matrix(ieeg_h, fs=fs)
    # Patolojik iEEG
    ieeg_p, fs = generate_synthetic_ieeg(pathological=True, seed=123)
    W_p = compute_plv_matrix(ieeg_p, fs=fs)
    
    # (Buradan sonra Ising, VQE, VQC vs. aynı işlemler)
    # ...