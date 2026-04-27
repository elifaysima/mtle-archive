# -*- coding: utf-8 -*-
"""
Created on Fri Apr 24 01:05:25 2026

@author: Lenovo
"""

"""
MTLE iEEG Kuantum Sistemi – Çoklu Açık Veri Seti Desteği
==========================================================
DATASETS sözlüğünü doldurun, sonra python mtle_ieeg_multi.py
"""
DATASETS = {
    "ds003029": {
        "base_dir": "C:/Users/Lenovo/Desktop/ds003029",
        "channel_selection_mode": "auto",
        "target_channels": 25,
        "duration_sec": 60,
        "electrode_layout_file": "electrode_layout.xlsx",
    },
}
import numpy as np
import time, os, sys
import pandas as pd
from scipy.signal import butter, filtfilt, hilbert
from qiskit.quantum_info import SparsePauliOp
from qiskit_algorithms import VQE
from qiskit_algorithms.optimizers import COBYLA
from qiskit.circuit.library import TwoLocal
from qiskit.primitives import StatevectorEstimator, StatevectorSampler
import pennylane as qml
from pennylane import numpy as pnp
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from qiskit_machine_learning.algorithms import VQC
from qiskit.circuit.library import ZZFeatureMap, RealAmplitudes
import mne

# ============================= KONFİGÜRASYON =============================
# Her anahtar bir veri setini temsil eder, değer olarak ayarlar sözlüğü alır.
DATASETS = {
    "ds003029": {
        "base_dir": "C:/Users/Lenovo/Desktop/ds003029",   # indirdiğin ana klasör
        "channel_selection_mode": "auto",       # "auto": hippokamp/amigdala kanalları otomatik bul
        "target_channels": 25,                  # toplam kanal sayısı
        "duration_sec": 60,
        "electrode_layout_file": "electrode_layout.xlsx", # ana dizindeki dosya
        # Eğer elle seçmek istersen "channel_names": ["HC1",...] ekle
    },
    # İleride ds003844 ekleyeceğin zaman buraya benzer bir blok ekle!
}
# ========================================================================

def bandpass_filter(data, low=1, high=40, fs=1000, order=4):
    nyq = 0.5 * fs
    lowcut = low / nyq; highcut = high / nyq
    b, a = butter(order, [lowcut, highcut], btype='band')
    return filtfilt(b, a, data, axis=1)

def compute_plv_matrix(data, fs=1000):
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
    return np.tanh(plv * 2 - 1)

def get_channels_from_layout(excel_path, max_channels, keywords=['hippocampus','amygdala']):
    """Otomatik elektrot seçimi: Excel'de anatomik bölge sütununda anahtar kelimeleri arar."""
    df = pd.read_excel(excel_path)
    # Sütun isimlerini standartlaştırmaya çalış
    cols = [c.lower() for c in df.columns]
    chan_col = None; region_col = None
    for c in df.columns:
        if 'channel' in c.lower(): chan_col = c
        if 'region' in c.lower() or 'label' in c.lower(): region_col = c
    if chan_col is None or region_col is None:
        raise ValueError("Excel'de Channel ve Region sütunu bulunamadı.")
    # Filtrele
    mask = df[region_col].astype(str).str.lower().str.contains('|'.join(keywords))
    selected = df.loc[mask, chan_col].unique().tolist()
    if len(selected) > max_channels:
        selected = selected[:max_channels]
    print(f"[OTOMATİK SEÇİM] {len(selected)} kanal bulundu: {selected[:5]}...")
    return selected

def load_ieeg_and_compute_plv(cfg):
    """
    Klasördeki TÜM uyumlu iEEG dosyalarını (edf/vhdr/set) bulur,
    zaman ekseninde birleştirir, seçilen kanalları alır ve PLV matrisini hesaplar.
    """
    import mne
    base = cfg['base_dir']
    subs = [d for d in os.listdir(base) if d.startswith('sub-')]
    if not subs:
        raise FileNotFoundError(f"{base} içinde katılımcı bulunamadı.")
    sub = subs[0]
    ses_dir = os.path.join(base, sub)
    ses_dirs = [d for d in os.listdir(ses_dir) if d.startswith('ses-')]
    if ses_dirs:
        ses_dir = os.path.join(ses_dir, ses_dirs[0])
    ieeg_dir = os.path.join(ses_dir, 'ieeg')
    if not os.path.isdir(ieeg_dir):
        ieeg_dir = ses_dir

    # Tüm uyumlu dosyaları topla
    valid_extensions = ['.edf', '.vhdr', '.set']
    file_list = []
    for f in sorted(os.listdir(ieeg_dir)):
        if any(f.endswith(ext) for ext in valid_extensions):
            file_list.append(os.path.join(ieeg_dir, f))
    if not file_list:
        raise FileNotFoundError(
            f"{ieeg_dir} içinde {valid_extensions} uzantılı dosya bulunamadı.\n"
            f"Mevcut dosyalar: {os.listdir(ieeg_dir)}"
        )

    print(f"✅ Bulunan {len(file_list)} adet iEEG dosyası:")
    for f in file_list:
        print(f"   - {os.path.basename(f)}")

    # İlk dosyayı oku, sonra diğerlerini ekle
    def read_raw(path):
        if path.endswith('.edf'):
            return mne.io.read_raw_edf(path, preload=True)
        elif path.endswith('.vhdr'):
            return mne.io.read_raw_brainvision(path, preload=True)
        elif path.endswith('.set'):
            return mne.io.read_raw_eeglab(path, preload=True)
        else:
            raise RuntimeError("Desteklenmeyen format.")

    raw = read_raw(file_list[0])
    for f in file_list[1:]:
        raw.append(read_raw(f))

    print(f"🔗 Toplam kayıt süresi: {raw.times[-1]:.1f} saniye, kanal sayısı: {raw.info['nchan']}")

    # Kanal seçimi (önceki ile aynı)
    if cfg.get('channel_names'):
        chosen = cfg['channel_names']
    else:
        layout_file = os.path.join(base, cfg.get('electrode_layout_file', 'electrode_layout.xlsx'))
        if os.path.exists(layout_file):
            chosen = get_channels_from_layout(layout_file, cfg['target_channels'])
        else:
            chosen = raw.ch_names[:cfg['target_channels']]
    print(f"🎯 Seçilen kanallar ({len(chosen)}): {chosen[:10]}...")
    raw.pick_channels(chosen)

    fs = raw.info['sfreq']
    data = raw.get_data()
    dur = cfg.get('duration_sec')
    if dur:
        n_samp = int(dur * fs)
        if data.shape[1] > n_samp:
            data = data[:, :n_samp]

    return compute_plv_matrix(data, fs=fs)
# ---------- Kuantum ve ML fonksiyonları (öncekiyle aynı) ----------
def build_ising_hamiltonian(W, bias=None):
    n = W.shape[0]
    if bias is None: bias = np.zeros(n)
    pauli_list, coeff_list = [], []
    for i in range(n):
        for j in range(i+1, n):
            if abs(W[i,j]) > 1e-6:
                label = ['I']*n; label[i]='Z'; label[j]='Z'
                pauli_list.append(''.join(label))
                coeff_list.append(-W[i,j])
    for i in range(n):
        if abs(bias[i]) > 1e-6:
            label = ['I']*n; label[i]='Z'
            pauli_list.append(''.join(label))
            coeff_list.append(-bias[i])
    if not pauli_list:
        return SparsePauliOp(['I'*n], coeffs=[0.0])
    return SparsePauliOp(pauli_list, coeffs=np.array(coeff_list))

def run_vqe(H, n_qubits=5):
    n_qubits = min(n_qubits, H.num_qubits)
    reduced_ops, coeffs = [], []
    for op, coeff in zip(H.paulis, H.coeffs):
        label = str(op)[:n_qubits]
        if len(label) < n_qubits: label += 'I'*(n_qubits-len(label))
        reduced_ops.append(label)
        coeffs.append(coeff)
    H_red = SparsePauliOp(reduced_ops, coeffs=np.array(coeffs))
    ansatz = TwoLocal(n_qubits, 'ry', 'cz', reps=2, entanglement='linear')
    opt = COBYLA(maxiter=100)
    vqe = VQE(StatevectorEstimator(), ansatz, opt)
    res = vqe.compute_minimum_eigenvalue(H_red)
    qc = ansatz.assign_parameters(res.optimal_point)
    qc.measure_all()
    sampler = StatevectorSampler(seed=42)
    job = sampler.run([qc], shots=4096)
    counts = job.result()[0].data.meas.get_counts()
    max_bit = max(counts, key=counts.get)
    return res.optimal_value, max_bit, counts

n_wires_qmc = 5
dev_qmc = qml.device("default.qubit", wires=n_wires_qmc)
@qml.qnode(dev_qmc)
def born_machine(params, n_layers=2):
    for l in range(n_layers):
        for i in range(n_wires_qmc):
            qml.RY(params[l*n_wires_qmc + i], wires=i)
        for i in range(n_wires_qmc-1):
            qml.CZ(wires=[i, i+1])
    for i in range(n_wires_qmc):
        qml.RY(params[n_layers*n_wires_qmc + i], wires=i)
    return qml.probs(wires=range(n_wires_qmc))

def sample_activation_distribution(num_samples=500):
    params = pnp.random.randn(2*n_wires_qmc + n_wires_qmc)
    samples = []
    for _ in range(num_samples):
        probs = born_machine(params)
        idx = np.random.choice(len(probs), p=probs)
        bitstring = format(idx, f'0{n_wires_qmc}b')
        samples.append(bitstring)
    return samples

def extract_features_from_samples(samples, n=n_wires_qmc):
    mag = np.mean([[1 if b[i]=='1' else -1 for i in range(n)] for b in samples], axis=0)
    arr = np.array([[int(b[i]) for i in range(n)] for b in samples], dtype=float)
    arr += np.random.randn(*arr.shape) * 1e-8
    corr = np.corrcoef(arr.T)
    triu = corr[np.triu_indices(n, k=1)]
    feats = np.concatenate([mag, triu])
    feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)
    return feats

def create_dataset(n_samples=40):
    X, y = [], []
    for i in range(n_samples):
        samp = sample_activation_distribution(200)
        X.append(extract_features_from_samples(samp))
        y.append(0 if i < n_samples//2 else 1)
    return np.array(X), np.array(y)

def compare_classifiers(X_tr, y_tr, X_te, y_te):
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)
    results = {}
    for name, clf in [('SVM', SVC(kernel='rbf')),
                      ('RandomForest', RandomForestClassifier(n_estimators=100))]:
        start = time.time()
        clf.fit(X_tr_s, y_tr)
        pred = clf.predict(X_te_s)
        results[name] = {'acc': accuracy_score(y_te, pred),
                         'f1': f1_score(y_te, pred, average='binary'),
                         'time': time.time()-start}
    return results

def extract_mri_features_synthetic(mtle_type='healthy'):
    if mtle_type == 'healthy':
        left_hpc = np.random.normal(2800,200); right_hpc = np.random.normal(2850,200)
        left_amyg = np.random.normal(1600,150); right_amyg = np.random.normal(1620,150)
    else:
        left_hpc = np.random.normal(1900,250); right_hpc = np.random.normal(2850,200)
        left_amyg = np.random.normal(1100,180); right_amyg = np.random.normal(1600,150)
    return np.array([left_hpc, right_hpc, left_amyg, right_amyg, left_hpc/right_hpc, left_amyg/right_amyg])

def create_mri_dataset(n=50):
    X, y = [], []
    for i in range(n):
        if i < n//2:
            X.append(extract_mri_features_synthetic('healthy')); y.append(0)
        else:
            X.append(extract_mri_features_synthetic('pathological')); y.append(1)
    return np.array(X), np.array(y)

# ====================== ANA AKIŞ ======================
if __name__ == "__main__":
    print("🚀 MTLE Çoklu Veri Seti Kuantum Analizi")
    dataset_names = list(DATASETS.keys())
    if len(dataset_names) == 0:
        print("Hiç veri seti tanımlanmamış.")
        sys.exit(1)

    # Şimdilik sadece ilk veri setini çalıştırıyoruz, döngüyle tümü de taranabilir.
    ds_name = dataset_names[0]
    cfg = DATASETS[ds_name]
    print(f"\n Veri seti: {ds_name}")
    W = load_ieeg_and_compute_plv(cfg)
    print(f"PLV matris boyutu: {W.shape}")

    # Sağlıklı/patolojik ayrımı için gerçek veri elimizde tek sınıf olabilir.
    # Bu yüzden sentetik patolojik ile karşılaştırma yapalım.
    from scipy.stats import zscore
    ieeg_p, fs = (lambda: (np.zeros((25,30000)), 1000))() # placeholder
    # Sentetik patolojik sinyal
    def generate_synthetic_ieeg_quick(patho=True):
        rng = np.random.default_rng(99)
        t = np.arange(30000)/1000
        base = np.sin(2*np.pi*10*t)
        data = np.array([np.roll(base, int(rng.uniform(0,0.03)*1000)) + rng.normal(0,0.3,30000) for _ in range(25)])
        if patho:
            sync = np.sin(2*np.pi*8*t)*0.7
            data[:10] += sync
            data[20:25] += sync
        return data, 1000
    ieeg_patho, fs_p = generate_synthetic_ieeg_quick(True)
    W_patho = compute_plv_matrix(ieeg_patho, fs=fs_p)

    H_healthy = build_ising_hamiltonian(W)
    H_patho = build_ising_hamiltonian(W_patho)

    print("\nVQE analizi...")
    e_h, bits_h, _ = run_vqe(H_healthy, n_qubits=5)
    e_p, bits_p, _ = run_vqe(H_patho, n_qubits=5)
    print(f"Sağlıklı (gerçek) E: {e_h:.4f}, Patolojik (sentetik) E: {e_p:.4f}, ΔE: {abs(e_h-e_p):.4f}")

    # Sınıflandırma (örnek)
    X_hh, y_hh = create_dataset(40)
    X_mri, y_mri = create_mri_dataset(40)
    X_combined = np.hstack([X_hh[:40], X_mri[:40]])
    y_combined = y_hh[:40]
    X_combined = np.nan_to_num(X_combined)

    X_tr, X_te, y_tr, y_te = train_test_split(X_combined, y_combined, test_size=0.3, stratify=y_combined)
    print("\nKlasik sınıflandırıcılar:")
    for name, res in compare_classifiers(X_tr, y_tr, X_te, y_te).items():
        print(f"  {name}: Acc={res['acc']:.2f}, F1={res['f1']:.2f}")

    feature_dim = 5
    vqc = VQC(feature_map=ZZFeatureMap(feature_dim, reps=1),
              ansatz=RealAmplitudes(num_qubits=feature_dim, reps=1),
              sampler=StatevectorSampler(seed=42),
              optimizer=COBYLA(maxiter=50))
    vqc.fit(X_tr[:, :feature_dim], y_tr)
    vqc_pred = vqc.predict(X_te[:, :feature_dim])
    print(f"VQC doğruluğu: {accuracy_score(y_te, vqc_pred):.2f}")
    print("✅ Tamamlandı.")