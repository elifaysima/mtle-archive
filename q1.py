
"""
MTLE iEEG Kuantum Tanı Sistemi – Sentetik & Gerçek Veri Desteği
================================================================
Nasıl Kullanılır:
1. KULLANIM_TURU = "sentetik"  → Hiçbir dosyaya gerek yok, yapay sinyaller üretir.
2. KULLANIM_TURU = "gercek"    → GERCEK_EDF_DOSYASI yolundaki .edf'yi okur.
   (Gerçek veri için mne kütüphanesi gerekir: pip install mne)
"""

import numpy as np
import time
import sys

# ======================== AYARLAR ========================
KULLANIM_TURU = "sentetik"          # "sentetik" veya "gercek"
GERCEK_EDF_DOSYASI = "hasta.edf"    # Gerçek .edf dosyasının tam yolu
N_KANAL = 25                         # Kullanılacak kanal sayısı
DURATION_SN = 60                     # Gerçek veriden kaç saniye alınacak
# =========================================================

# ---------- 1. iEEG Veri İşleme Modülü ----------
def bandpass_filter(data, low=1, high=40, fs=1000, order=4):
    """Band geçiren filtre (1-40 Hz)."""
    from scipy.signal import butter, filtfilt
    nyq = 0.5 * fs
    lowcut = low / nyq
    highcut = high / nyq
    b, a = butter(order, [lowcut, highcut], btype='band')
    return filtfilt(b, a, data, axis=1)

def compute_plv_matrix(data, fs=1000):
    """Çok kanallı iEEG sinyalinden PLV bağlantı matrisi hesaplar."""
    filtered = bandpass_filter(data, low=1, high=40, fs=fs)
    from scipy.signal import hilbert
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
    plv = np.tanh(plv * 2 - 1)   # -1..1 arası
    return plv

def generate_synthetic_ieeg(n_channels=25, n_samples=30000, fs=1000,
                            pathological=False, seed=42):
    """
    Sentetik iEEG sinyali üretir.
    Patolojik ise hipokampus-amigdala arası aşırı senkronizasyon ekler.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(n_samples) / fs
    base = np.sin(2 * np.pi * 10 * t)   # 10 Hz alfa
    data = np.zeros((n_channels, n_samples))
    for i in range(n_channels):
        delay = int(rng.uniform(0, 0.03) * fs)
        noise = rng.normal(0, 0.3, n_samples)
        data[i] = np.roll(base, delay) + noise
    if pathological:
        sync_signal = np.sin(2 * np.pi * 8 * t) * 0.7
        data[:10] += sync_signal      # hipokampus kanalları
        data[20:25] += sync_signal    # amigdala kanalları
    return data, fs

def load_real_ieeg_and_compute_plv(edf_path, channel_names=None,
                                   duration=None, n_channels=None):
    """
    Gerçek .edf dosyasından iEEG yükler ve PLV matrisi döndürür.
    channel_names: Seçilecek kanal isimleri listesi (None ise tümü).
    duration: Saniye (None ise tüm kayıt).
    n_channels: İstenen kanal sayısı (None ise hepsi).
    """
    import mne
    raw = mne.io.read_raw_edf(edf_path, preload=True)
    if channel_names is not None:
        raw.pick_channels(channel_names)
    fs = raw.info['sfreq']
    data, times = raw.get_data(return_times=True)
    if duration is not None:
        n_samp = int(duration * fs)
        data = data[:, :n_samp]
    if n_channels is not None and data.shape[0] > n_channels:
        # İlk n_channels kanalı al (ya da belirli bir seçim yap)
        data = data[:n_channels, :]
    return compute_plv_matrix(data, fs=fs)

# ---------- 2. Kuantum Modülleri (Değişmedi) ----------
from qiskit.quantum_info import SparsePauliOp
from qiskit_algorithms import VQE
from qiskit_algorithms.optimizers import COBYLA
from qiskit.circuit.library import TwoLocal
from qiskit.primitives import StatevectorEstimator, StatevectorSampler
import pennylane as qml
from pennylane import numpy as pnp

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

def run_vqe(H, n_qubits=None):
    if n_qubits is None: n_qubits = H.num_qubits
    n_qubits = min(n_qubits, 5)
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

# PennyLane doğum makinası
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

# ---------- 3. Klasik ML ve MRI ----------
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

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
        left_hpc = np.random.normal(2800, 200)
        right_hpc = np.random.normal(2850, 200)
        left_amyg = np.random.normal(1600, 150)
        right_amyg = np.random.normal(1620, 150)
    else:
        left_hpc = np.random.normal(1900, 250)
        right_hpc = np.random.normal(2850, 200)
        left_amyg = np.random.normal(1100, 180)
        right_amyg = np.random.normal(1600, 150)
    asim_hpc = left_hpc / right_hpc
    asim_amyg = left_amyg / right_amyg
    return np.array([left_hpc, right_hpc, left_amyg, right_amyg, asim_hpc, asim_amyg])

def create_mri_dataset(n=50):
    X, y = [], []
    for i in range(n):
        if i < n//2:
            X.append(extract_mri_features_synthetic('healthy'))
            y.append(0)
        else:
            X.append(extract_mri_features_synthetic('pathological'))
            y.append(1)
    return np.array(X), np.array(y)

# ---------- 4. VQC (basitleştirilmiş) ----------
from qiskit_machine_learning.algorithms import VQC
from qiskit.circuit.library import ZZFeatureMap, RealAmplitudes

# ---------- 5. ANA AKIŞ ----------
if __name__ == "__main__":
    print("🚀 MTLE iEEG Kuantum Sistemi (Sentetik & Gerçek)")
    print(f"   Mod: {KULLANIM_TURU.upper()}")

    # --- iEEG Bağlantı Matrisi Elde Et ---
    if KULLANIM_TURU.lower() == "sentetik":
        print("Sentetik iEEG sinyalleri üretiliyor...")
        # Sağlıklı örnek (sınıflandırma için daha sonra veri seti oluşturacağız)
        ieeg_h, fs = generate_synthetic_ieeg(n_channels=N_KANAL, pathological=False, seed=42)
        W = compute_plv_matrix(ieeg_h, fs=fs)
        # Burada tek bir matris elde ettik; aslında sağlıklı/patolojik iki ayrı matris VQE için lazım.
        # VQE ve VQC için aynı veri yapısını kullanacağız. Aşağıda sağlıklı ve patolojik ayrı ayrı üreteceğiz.
        # Ana analizi yapmak için hem sağlıklı hem patolojik matrisleri oluşturalım.
        W_healthy = compute_plv_matrix(generate_synthetic_ieeg(N_KANAL, pathological=False, seed=42)[0], fs=fs)
        W_patho = compute_plv_matrix(generate_synthetic_ieeg(N_KANAL, pathological=True, seed=123)[0], fs=fs)
        print("✅ Sentetik veriden sağlıklı ve patolojik PLV matrisleri hesaplandı.")
    elif KULLANIM_TURU.lower() == "gercek":
        # Gerçek .edf dosyasından matris al
        try:
            import mne
        except ImportError:
            print("HATA: mne kütüphanesi yüklü değil. Lütfen 'pip install mne' yapın.")
            sys.exit(1)
        print(f"Gerçek iEEG dosyası yükleniyor: {GERCEK_EDF_DOSYASI}")
        W = load_real_ieeg_and_compute_plv(GERCEK_EDF_DOSYASI, duration=DURATION_SN, n_channels=N_KANAL)
        # Gerçek veride sağlıklı/patolojik ayrımı yok, sadece bir hasta verisi olabilir.
        # VQE ve VQC için elimizdeki matrisi kullanacağız, etiket dışarıdan verilmeli.
        # Bu örnekte, sağlıklı/patolojik iki farklı .edf dosyası olsaydı onları yüklerdik.
        # Burada basitlik olsun diye gerçek veriyi sağlıklı kabul edip sentetik patolojik ile karşılaştıralım.
        W_healthy = W
        W_patho = compute_plv_matrix(generate_synthetic_ieeg(N_KANAL, pathological=True, seed=99)[0], fs=1000)
        print("✅ Gerçek veri yüklendi. (Patolojik matris sentetik olarak eklendi.)")
    else:
        raise ValueError("KULLANIM_TURU yalnızca 'sentetik' veya 'gercek' olabilir.")

    # --- 2. Ising Hamiltonian ---
    H_healthy = build_ising_hamiltonian(W_healthy)
    H_patho = build_ising_hamiltonian(W_patho)

    # --- 3. VQE ---
    print("\nVQE analizi...")
    e_h, bits_h, _ = run_vqe(H_healthy, n_qubits=5)
    e_p, bits_p, _ = run_vqe(H_patho, n_qubits=5)
    print(f"Sağlıklı taban enerjisi: {e_h:.4f}, baskın: {bits_h}")
    print(f"Patolojik taban enerjisi: {e_p:.4f}, baskın: {bits_p}")
    print(f"ΔE = {abs(e_h-e_p):.4f}")

    # --- 4. QMC ve Öznitelik + MRI Veri Seti ---
    X_hh, y_hh = create_dataset(40)
    X_mri, y_mri = create_mri_dataset(40)
    min_len = min(len(X_hh), len(X_mri))
    X_combined = np.hstack([X_hh[:min_len], X_mri[:min_len]])
    y_combined = y_hh[:min_len]
    X_combined = np.nan_to_num(X_combined)

    X_tr, X_te, y_tr, y_te = train_test_split(X_combined, y_combined,
                                              test_size=0.3, stratify=y_combined, random_state=42)

    # --- 5. Klasik ML ---
    print("\nKlasik sınıflandırıcılar:")
    klasik_res = compare_classifiers(X_tr, y_tr, X_te, y_te)
    for name, res in klasik_res.items():
        print(f"  {name}: Acc={res['acc']:.2f}, F1={res['f1']:.2f}, Süre={res['time']:.3f}s")

    # --- 6. VQC ---
    print("\nVQC eğitimi...")
    feature_dim = 5
    vqc = VQC(feature_map=ZZFeatureMap(feature_dim, reps=1),
              ansatz=RealAmplitudes(num_qubits=feature_dim, reps=1),
              sampler=StatevectorSampler(seed=42),
              optimizer=COBYLA(maxiter=50))
    vqc.fit(X_tr[:, :feature_dim], y_tr)
    vqc_pred = vqc.predict(X_te[:, :feature_dim])
    vqc_acc = accuracy_score(y_te, vqc_pred)
    print(f"  VQC doğruluğu: {vqc_acc:.2f}")

    print("\n==============================")
    print("ÖZET")
    print(f"VQE ΔE: {abs(e_h-e_p):.4f}")
    for name, res in klasik_res.items():
        print(f"{name} Acc: {res['acc']:.2f}")
    print(f"VQC Acc: {vqc_acc:.2f}")
    print("✅ Tamamlandı.")