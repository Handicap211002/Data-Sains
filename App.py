import pandas as pd
import tkinter as tk
from tkinter import messagebox
import joblib
import numpy as np
import os
import subprocess
import sys
from tensorflow.keras.models import load_model

# ==========================
# KONFIGURASI PATH
# ==========================
MODEL_DIR = "models"
REQUIRED_MODELS = [
    "svm_classifier.pkl",
    "bp_classifier.pkl",
    "lstm_classifier.h5"
]

# ==========================
# LABEL MAP (SESUIAI main.py)
# ==========================
label_map = {
    0: "sangat tidak cocok",
    1: "tidak cocok",
    2: "meragukan",
    3: "cocok",
    4: "sangat cocok"
}

# ==========================
# NORMALISASI (SAMA DENGAN main.py)
# ==========================
def normalisasi_ips(ips1, ips2):
    rata = (ips1 + ips2) / 2
    normalisasi_rata = rata / 4

    selisih = ips2 - ips1
    status = (selisih + 4) / 8

    return pd.DataFrame(
        [[normalisasi_rata, status]],
        columns=["normalisasi_rata_rata", "status"]
    )

# ==========================
# PREPARE DATA UNTUK LSTM
# ==========================
def prepare_lstm(X):
    return X.values.reshape((X.shape[0], 1, X.shape[1]))

# ==========================
# CEK & TRAIN MODEL
# ==========================
def cek_dan_train_model():
    os.makedirs(MODEL_DIR, exist_ok=True)

    if all(os.path.exists(os.path.join(MODEL_DIR, m)) for m in REQUIRED_MODELS):
        return True

    jawab = messagebox.askyesno(
        "Model belum tersedia",
        "Model belum lengkap.\n\nJalankan training (main.py) sekarang?"
    )

    if not jawab:
        messagebox.showerror(
            "Model Tidak Ada",
            "Aplikasi tidak dapat berjalan tanpa model."
        )
        return False

    try:
        subprocess.run([sys.executable, "main.py"], check=True)
        messagebox.showinfo("Selesai", "Training selesai.")
        return True
    except Exception as e:
        messagebox.showerror("Error", str(e))
        return False

# ==========================
# PREDIKSI
# ==========================
def prediksi_model():
    try:
        ips1 = float(entry_ips1.get())
        ips2 = float(entry_ips2.get())
        if not (0 <= ips1 <= 4 and 0 <= ips2 <= 4):
            raise ValueError
    except ValueError:
        messagebox.showerror(
            "Input Salah",
            "Masukkan IPS1 dan IPS2 antara 0 sampai 4"
        )
        return

    if not cek_dan_train_model():
        return

    X = normalisasi_ips(ips1, ips2)

    # =====================
    # LOAD MODEL
    # =====================
    svm_model = joblib.load(os.path.join(MODEL_DIR, "svm_classifier.pkl"))
    bp_model = joblib.load(os.path.join(MODEL_DIR, "bp_classifier.pkl"))
    lstm_model = load_model(os.path.join(MODEL_DIR, "lstm_classifier.h5"))

    # =====================
    # SVM
    # =====================
    svm_class = svm_model.predict(X)[0]
    svm_conf = svm_model.decision_function(X)
    svm_conf = (1 / (1 + np.exp(-abs(svm_conf)))).max() * 100

    # =====================
    # BACKPROPAGATION (MLP)
    # =====================
    bp_class = bp_model.predict(X)[0]
    bp_conf = bp_model.predict_proba(X).max() * 100

    # =====================
    # LSTM
    # =====================
    X_lstm = prepare_lstm(X)
    lstm_prob = lstm_model.predict(X_lstm)
    lstm_class = np.argmax(lstm_prob, axis=1)[0]
    lstm_conf = lstm_prob.max() * 100

    # =====================
    # OUTPUT
    # =====================
    hasil_var.set(
        f"SVM Classifier\n"
        f"  Hasil     : {label_map[svm_class]}\n"
        f"  Keyakinan : {svm_conf:.2f}%\n\n"

        f"Backpropagation (MLP)\n"
        f"  Hasil     : {label_map[bp_class]}\n"
        f"  Keyakinan : {bp_conf:.2f}%\n\n"

        f"LSTM\n"
        f"  Hasil     : {label_map[lstm_class]}\n"
        f"  Keyakinan : {lstm_conf:.2f}%"
    )

# ==========================
# GUI
# ==========================
root = tk.Tk()
root.title("Prediksi Kecocokan (SVM • BP • LSTM)")
root.geometry("520x420")
root.resizable(False, False)

tk.Label(root, text="Input Nilai IPS", font=("Arial", 14, "bold")).pack(pady=10)

frame = tk.Frame(root)
frame.pack(pady=10)

tk.Label(frame, text="IPS 1 (0–4):").grid(row=0, column=0, padx=5, pady=5)
entry_ips1 = tk.Entry(frame, width=10)
entry_ips1.grid(row=0, column=1)

tk.Label(frame, text="IPS 2 (0–4):").grid(row=1, column=0, padx=5, pady=5)
entry_ips2 = tk.Entry(frame, width=10)
entry_ips2.grid(row=1, column=1)

tk.Button(
    root,
    text="Prediksi",
    font=("Arial", 11, "bold"),
    bg="#4CAF50",
    fg="white",
    width=15,
    command=prediksi_model
).pack(pady=15)

hasil_var = tk.StringVar()
tk.Label(
    root,
    textvariable=hasil_var,
    justify="left",
    anchor="w",
    bg="#f0f0f0",
    relief="sunken",
    padx=10,
    pady=10
).pack(fill="both", expand=True, padx=15, pady=10)

root.mainloop()
