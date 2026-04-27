# -*- coding: utf-8 -*-
"""
Created on Thu Apr 23 22:20:11 2026

@author: Lenovo
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MTLE Kuantum-Klasik Hibrit Tanı Destek Sistemi (NaN Korumalı Temiz Sürüm)
- Sentetik biyolojik ağırlık matrisleri ile çalışır
- Ising Hamiltonian, VQE, QMC, VQC ve Klasik ML karşılaştırması
- MRI sentetik öznitelikler ile zenginleştirme
- Tüm adımlarda NaN kontrolü ve otomatik temizlik yapılmaktadır
"""

import numpy as np
import time
import warnings
warnings.filterwarnings('ignore')

# ========== 1. SİNAPTİK AĞIRLIK MATRİSLERİ ==========
def synthetic_weight_matrix(N=25, seed=42, pathological=False):
    """
    Sağlıklı ve patolojik (MTLE) beyin ağları için yapay bağlantı matrisi.
    Patolojik ağda: hipokampus (ilk 10 nöron) zayıflar,
    amigdala (son 5 nöron) aşırı bağlantı yapar.
    """
    rng = np.random.default_rng(seed)
    W = rng.normal(0, 0.3, (N, N))
    W = (W + W.T) / 2
    np.fill_diagonal(W, 0)
    
    if pathological:
        W[:10, :10] *= 0.4       # CA1-CA3 zayıflaması
        W[20:, 20:] += 0.8       # Amigdala hiper-bağlantısı
    else:
        W[:10, :10] *= 1.0
        W[20:, 20:] += 0.2
    
    W = np.tanh(W * 1.2)         # -1...1 arası
    np.fill_diagonal(W, 0)
    return W

# ========== 2. ISING HAMILTONIAN KODLAMASI ==========
from qiskit.quantum_info import SparsePauliOp

def build_ising_hamiltonian(W, bias=None):
    """Sinaptik ağırlık matrisinden Ising Hamiltonian'ını oluşturur."""
    n = W.shape[0]
    if bias is None:
        bias = np.zeros(n)
    pauli_list = []
    coeff_list = []
    for i in range(n):
        for j in range(i+1, n):
            if abs(W[i, j]) > 1e-6:
                label = ['I']*n
                label[i] = 'Z'
                label[j] = 'Z'
                pauli_list.append(''.join(label))
                coeff_list.append(-W[i, j])
    for i in range(n):
        if abs(bias[i]) > 1e-6:
            label = ['I']*n
            label[i] = 'Z'
            pauli_list.append(''.join(label))
            coeff_list.append(-bias[i])
    if not pauli_list:
        return SparsePauliOp(['I'*n], coeffs=[0.0])
    return SparsePauliOp(pauli_list, coeffs=np.array(coeff_list))

# ========== 3. VQE (TABAN DURUMU ANALİZİ) ==========
from qiskit_algorithms import VQE
from qiskit_algorithms.optimizers import COBYLA
from qiskit.circuit.library import TwoLocal
from qiskit.primitives import StatevectorEstimator, StatevectorSampler

def run_vqe(H, n_qubits=None):
    """VQE kullanarak temel durum enerjisini ve spin konfigürasyonunu bulur."""
    if n_qubits is None:
        n_qubits = H.num_qubits
    n_qubits = min(n_qubits, 5)
    
    # Hamiltonian'ı seçilen qubit sayısına indirge
    reduced_ops = []
    coeffs = []
    for op, coeff in zip(H.paulis, H.coeffs):
        label = str(op)[:n_qubits]
        if len(label) < n_qubits:
            label += 'I' * (n_qubits - len(label))
        reduced_ops.append(label)
        coeffs.append(coeff)
    H_reduced = SparsePauliOp(reduced_ops, coeffs=np.array(coeffs))
    
    ansatz = TwoLocal(n_qubits, 'ry', 'cz', reps=2, entanglement='linear')
    optimizer = COBYLA(maxiter=100)
    vqe = VQE(StatevectorEstimator(), ansatz, optimizer)
    result = vqe.compute_minimum_eigenvalue(H_reduced)
    
    # En olası bitstring'i sample et
    qc = ansatz.assign_parameters(result.optimal_point)
    qc.measure_all()
    sampler = StatevectorSampler(seed=42)
    job = sampler.run([qc], shots=4096)
    counts = job.result()[0].data.meas.get_counts()
    max_bit = max(counts, key=counts.get)
    
    return result.optimal_value, max_bit, counts

# ========== 4. KUANTUM DOĞUM MAKİNASI (QMC) ==========
import pennylane as qml
from pennylane import numpy as pnp

n_wires_qmc = 5
dev_qmc = qml.device("default.qubit", wires=n_wires_qmc)

@qml.qnode(dev_qmc)
def born_machine(params, n_layers=2):
    """Kuantum doğum makinası devresi."""
    for l in range(n_layers):
        for i in range(n_wires_qmc):
            qml.RY(params[l*n_wires_qmc + i], wires=i)
        for i in range(n_wires_qmc-1):
            qml.CZ(wires=[i, i+1])
    for i in range(n_wires_qmc):
        qml.RY(params[n_layers*n_wires_qmc + i], wires=i)
    return qml.probs(wires=range(n_wires_qmc))

def sample_activation_distribution(num_samples=500):
    """Doğum makinasından aktivasyon dağılımı örnekleri üretir."""
    params = pnp.random.randn(2 * n_wires_qmc + n_wires_qmc)
    samples = []
    for _ in range(num_samples):
        probs = born_machine(params)
        idx = np.random.choice(len(probs), p=probs)
        bitstring = format(idx, f'0{n_wires_qmc}b')
        samples.append(bitstring)
    return samples

# ========== 5. ÖZNİTELİK ÇIKARMA VE VQC ==========
from qiskit_machine_learning.algorithms import VQC
from qiskit.circuit.library import ZZFeatureMap, RealAmplitudes

def extract_features_from_samples(samples, n=n_wires_qmc):
    """
    Bitstring örneklerinden NaN-GÜVENLİ klasik öznitelik vektörü.
    Manyetizasyon + üst üçgen korelasyonlar + NaN temizliği.
    """
    mag = np.mean([[1 if b[i]=='1' else -1 for i in range(n)] for b in samples], axis=0)
    arr = np.array([[int(b[i]) for i in range(n)] for b in samples], dtype=float)
    # Sabit sütunlardan kurtulmak için çok küçük gürültü ekle
    arr += np.random.randn(*arr.shape) * 1e-8
    corr = np.corrcoef(arr.T)
    triu = corr[np.triu_indices(n, k=1)]
    feats = np.concatenate([mag, triu])
    # NaN veya sonsuz değerleri sıfırla
    feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)
    return feats

def create_dataset(n_samples=40):
    """Öznitelik vektörlerinden oluşan veri setini hazırlar."""
    X = []
    y = []
    for i in range(n_samples):
        samples = sample_activation_distribution(200)
        feats = extract_features_from_samples(samples)
        X.append(feats)
        y.append(0 if i < n_samples//2 else 1)
    return np.array(X, dtype=float), np.array(y, dtype=int)

# ========== 6. KLASİK MAKİNE ÖĞRENMESİ KARŞILAŞTIRMASI ==========
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

def compare_classifiers(X_train, y_train, X_test, y_test):
    """SVM ve Random Forest ile sınıflandırma performansını karşılaştırır."""
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    
    results = {}
    for name, clf in [('SVM', SVC(kernel='rbf')),
                      ('RandomForest', RandomForestClassifier(n_estimators=100))]:
        start = time.time()
        clf.fit(X_train_s, y_train)
        pred = clf.predict(X_test_s)
        results[name] = {
            'acc': accuracy_score(y_test, pred),
            'f1': f1_score(y_test, pred, average='binary'),
            'time': time.time() - start
        }
    return results

# ========== 7. MRI SENTETİK ÖZNİTELİKLERİ ==========
def extract_mri_features_synthetic(mtle_type='healthy'):
    """Sağlıklı/patolojik MRI hacimsel öznitelikleri üretir."""
    if mtle_type == 'healthy':
        left_hpc = np.random.normal(2800, 200)
        right_hpc = np.random.normal(2850, 200)
        left_amyg = np.random.normal(1600, 150)
        right_amyg = np.random.normal(1620, 150)
    else:
        left_hpc = np.random.normal(1900, 250)      # Hipokampal skleroz
        right_hpc = np.random.normal(2850, 200)
        left_amyg = np.random.normal(1100, 180)     # Amigdala atrofisi
        right_amyg = np.random.normal(1600, 150)
    
    asim_hpc = left_hpc / right_hpc
    asim_amyg = left_amyg / right_amyg
    return np.array([left_hpc, right_hpc, left_amyg, right_amyg, asim_hpc, asim_amyg])

def create_mri_dataset(n_patients=50):
    """MRI özniteliklerinden oluşan veri setini hazırlar."""
    X_mri = []
    y_mri = []
    for i in range(n_patients):
        if i < n_patients//2:
            feats = extract_mri_features_synthetic('healthy')
            y_mri.append(0)
        else:
            feats = extract_mri_features_synthetic('pathological')
            y_mri.append(1)
        X_mri.append(feats)
    return np.array(X_mri), np.array(y_mri)

# ========== 8. ANA PROGRAM AKIŞI ==========
if __name__ == "__main__":
    print("🚀 MTLE Kuantum-Klasik Hibrit Tanı Destek Sistemi")
    print("   (NaN korumalı, sentetik biyolojik ağırlık matrisleriyle)\n")
    
    # 1. Ağırlık matrisleri
    print("1. Sentetik sinaptik ağırlık matrisleri oluşturuluyor...")
    W_h = synthetic_weight_matrix(25, seed=42, pathological=False)
    W_p = synthetic_weight_matrix(25, seed=123, pathological=True)
    print(f"   Sağlıklı matris: min={W_h.min():.3f} max={W_h.max():.3f}")
    print(f"   Patolojik matris: min={W_p.min():.3f} max={W_p.max():.3f}")
    
    # 2. Ising Hamiltonian
    print("\n2. Ising Hamiltonian'ları oluşturuluyor...")
    H_healthy = build_ising_hamiltonian(W_h)
    H_pathological = build_ising_hamiltonian(W_p)
    print(f"   Sağlıklı Hamiltonian: {len(H_healthy.paulis)} terim")
    print(f"   Patolojik Hamiltonian: {len(H_pathological.paulis)} terim")
    
    # 3. VQE
    print("\n3. VQE ile taban durumu analizi (5 qubit)...")
    e_h, bits_h, dist_h = run_vqe(H_healthy, n_qubits=5)
    e_p, bits_p, dist_p = run_vqe(H_pathological, n_qubits=5)
    print(f"   Sağlıklı taban enerjisi: {e_h:.4f}, baskın örüntü: {bits_h}")
    print(f"   Patolojik taban enerjisi: {e_p:.4f}, baskın örüntü: {bits_p}")
    print(f"   Enerji farkı (ΔE): {abs(e_h - e_p):.4f}")
    
    # 4. QMC aktivasyon örnekleri
    print("\n4. Kuantum doğum makinası ile aktivasyon dağılımı örnekleniyor...")
    samples_h = sample_activation_distribution(300)
    samples_p = sample_activation_distribution(300)
    print(f"   Sağlıklı: {len(samples_h)} örnek, Patolojik: {len(samples_p)} örnek")
    
    # 5. Veri seti oluşturma ve birleştirme
    print("\n5. VQC ve klasik ML için veri seti hazırlanıyor...")
    X_hh, y_hh = create_dataset(40)
    X_mri, y_mri = create_mri_dataset(40)
    min_len = min(len(X_hh), len(X_mri))
    X_combined = np.hstack([X_hh[:min_len], X_mri[:min_len]])
    y_combined = y_hh[:min_len]
    
    # Ekstra NaN taraması
    if np.any(np.isnan(X_combined)) or np.any(np.isinf(X_combined)):
        print("   ⚠️  NaN/Inf bulundu, otomatik temizleniyor...")
        X_combined = np.nan_to_num(X_combined, nan=0.0, posinf=0.0, neginf=0.0)
    print(f"   Birleştirilmiş veri: {X_combined.shape[0]} örnek, {X_combined.shape[1]} öznitelik")
    
    # Eğitim/test ayrımı
    X_tr, X_te, y_tr, y_te = train_test_split(X_combined, y_combined, 
                                              test_size=0.3, stratify=y_combined, random_state=42)
    
    # 6. Klasik ML karşılaştırması
    print("\n6. Klasik ML yöntemleri karşılaştırılıyor...")
    classical_results = compare_classifiers(X_tr, y_tr, X_te, y_te)
    for name, res in classical_results.items():
        print(f"   {name}: Acc={res['acc']:.2f}, F1={res['f1']:.2f}, Time={res['time']:.3f}s")
    
    # 7. VQC eğitimi
    print("\n7. VQC (Variational Quantum Classifier) eğitiliyor...")
    feature_dim = 5   # İlk 5 özellik kullanılıyor
    vqc = VQC(feature_map=ZZFeatureMap(feature_dim, reps=1),
              ansatz=RealAmplitudes(num_qubits=feature_dim, reps=1),
              sampler=StatevectorSampler(seed=42),
              optimizer=COBYLA(maxiter=50))
    vqc.fit(X_tr[:, :feature_dim], y_tr)
    vqc_pred = vqc.predict(X_te[:, :feature_dim])
    vqc_acc = accuracy_score(y_te, vqc_pred)
    print(f"   VQC Test Doğruluğu: {vqc_acc:.2f}")
    
    # 8. Performans özet tablosu
    print("\n" + "="*50)
    print("📊 PERFORMANS ÖZETİ")
    print("="*50)
    print(f"{'Yöntem':<20} {'Doğruluk':<10} {'F1 Skoru':<10}")
    print("-"*40)
    for name, res in classical_results.items():
        print(f"{name:<20} {res['acc']:.2f}       {res['f1']:.2f}")
    print(f"{'VQC (kuantum)':<20} {vqc_acc:.2f}       -")
    print("-"*40)
    print(f"VQE enerji farkı (sağlıklı - patolojik): {abs(e_h - e_p):.4f}")
    print("="*50)
    
    print("\n✅ Proje başarıyla tamamlandı!")
    print("💡 Bu sürüm tamamen NaN güvenlidir.")