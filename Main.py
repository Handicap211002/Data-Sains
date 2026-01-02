import os
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score

from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.utils import to_categorical

# ======================================================
# KONFIGURASI FOLDER
# ======================================================
DATA_NORMAL = os.path.join("normalisasi", "data_normalisasi.xlsx")

SPLIT_DIR = "dataset"
MODEL_DIR = "models"
RESULT_DIR = "results"

os.makedirs(SPLIT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

# ======================================================
# MAPPING LABEL
# ======================================================
label_map = {
    "sangat tidak cocok": 0,
    "tidak cocok": 1,
    "meragukan": 2,
    "cocok": 3,
    "sangat cocok": 4
}

reverse_label_map = {v: k for k, v in label_map.items()}

# ======================================================
# LOAD DATA
# ======================================================
def load_data():
    df = pd.read_excel(DATA_NORMAL)

    X = df[["normalisasi_rata_rata", "status"]]
    y_class = df["keterangan_label"].map(label_map)

    return X, y_class, df

# ======================================================
# SPLIT DATA
# ======================================================
def split_data(X, y_class, df):
    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X,
        y_class,
        df.index,
        test_size=0.2,
        random_state=42,
        stratify=y_class
    )

    df.loc[idx_train].to_excel(os.path.join(SPLIT_DIR, "data_training.xlsx"), index=False)
    df.loc[idx_test].to_excel(os.path.join(SPLIT_DIR, "data_uji.xlsx"), index=False)

    return X_train, X_test, y_train, y_test, df.loc[idx_test]

# ======================================================
# SVM CLASSIFIER
# ======================================================
def svm_classifier(X_train, X_test, y_train, y_test):
    path = os.path.join(MODEL_DIR, "svm_classifier.pkl")

    if os.path.exists(path):
        model = joblib.load(path)
    else:
        model = SVC(kernel="rbf", C=10, gamma="scale", random_state=42)
        model.fit(X_train, y_train)
        joblib.dump(model, path)

    pred = model.predict(X_test)
    acc = accuracy_score(y_test, pred)

    return acc, pred

# ======================================================
# BACKPROPAGATION (MLP)
# ======================================================
def backpropagation_classifier(X_train, X_test, y_train, y_test):
    path = os.path.join(MODEL_DIR, "bp_classifier.pkl")

    if os.path.exists(path):
        model = joblib.load(path)
    else:
        model = MLPClassifier(
            hidden_layer_sizes=(10, 5),
            max_iter=5000,
            random_state=42
        )
        model.fit(X_train, y_train)
        joblib.dump(model, path)

    pred = model.predict(X_test)
    acc = accuracy_score(y_test, pred)

    return acc, pred

# ======================================================
# PREPROCESS DATA UNTUK LSTM
# ======================================================
def prepare_lstm(X, y=None):
    X_lstm = X.values.reshape((X.shape[0], 1, X.shape[1]))
    if y is not None:
        y_cat = to_categorical(y, num_classes=5)
        return X_lstm, y_cat
    return X_lstm

# ======================================================
# LSTM CLASSIFIER
# ======================================================
def lstm_classifier(X_train, X_test, y_train, y_test):
    path = os.path.join(MODEL_DIR, "lstm_classifier.h5")

    if os.path.exists(path):
        model = load_model(path)
    else:
        model = Sequential([
            LSTM(32, input_shape=(X_train.shape[1], X_train.shape[2])),
            Dense(16, activation="relu"),
            Dense(5, activation="softmax")
        ])

        model.compile(
            optimizer="adam",
            loss="categorical_crossentropy",
            metrics=["accuracy"]
        )

        model.fit(
            X_train, y_train,
            epochs=50,
            batch_size=16,
            verbose=0
        )

        model.save(path)

    loss, acc = model.evaluate(X_test, y_test, verbose=0)
    pred = np.argmax(model.predict(X_test), axis=1)

    return acc, pred

# ======================================================
# SIMPAN HASIL PREDIKSI
# ======================================================
def simpan_hasil_prediksi(X_test, df_test):
    svm = joblib.load(os.path.join(MODEL_DIR, "svm_classifier.pkl"))
    bp = joblib.load(os.path.join(MODEL_DIR, "bp_classifier.pkl"))
    lstm = load_model(os.path.join(MODEL_DIR, "lstm_classifier.h5"))

    svm_pred = svm.predict(X_test)
    bp_pred = bp.predict(X_test)

    X_lstm = prepare_lstm(X_test)
    lstm_pred = np.argmax(lstm.predict(X_lstm), axis=1)

    df = df_test.copy()

    df["prediksi_svm"] = svm_pred
    df["label_svm"] = df["prediksi_svm"].map(reverse_label_map)

    df["prediksi_bp"] = bp_pred
    df["label_bp"] = df["prediksi_bp"].map(reverse_label_map)

    df["prediksi_lstm"] = lstm_pred
    df["label_lstm"] = df["prediksi_lstm"].map(reverse_label_map)

    output_path = os.path.join(RESULT_DIR, "result.xlsx")
    df.to_excel(output_path, index=False)

    print(f"Hasil prediksi disimpan di: {output_path}")

# ======================================================
# MAIN
# ======================================================
def main():
    print("Memuat data...")
    X, y_class, df = load_data()

    print("Membagi data...")
    X_train, X_test, y_train, y_test, df_test = split_data(
        X, y_class, df
    )

    print("SVM Classifier...")
    acc_svm, _ = svm_classifier(X_train, X_test, y_train, y_test)

    print("Backpropagation...")
    acc_bp, _ = backpropagation_classifier(X_train, X_test, y_train, y_test)

    print("LSTM Classifier...")
    X_lstm_train, y_lstm_train = prepare_lstm(X_train, y_train)
    X_lstm_test, y_lstm_test = prepare_lstm(X_test, y_test)

    acc_lstm, _ = lstm_classifier(
        X_lstm_train, X_lstm_test,
        y_lstm_train, y_lstm_test
    )

    simpan_hasil_prediksi(X_test, df_test)

    with open(os.path.join(RESULT_DIR, "hasil_model.txt"), "w") as f:
        f.write(f"Akurasi SVM              : {acc_svm:.4f}\n")
        f.write(f"Akurasi Backpropagation : {acc_bp:.4f}\n")
        f.write(f"Akurasi LSTM             : {acc_lstm:.4f}\n")

    print("\n=== SELESAI ===")
    print(f"Akurasi SVM  : {acc_svm:.4f}")
    print(f"Akurasi BP   : {acc_bp:.4f}")
    print(f"Akurasi LSTM : {acc_lstm:.4f}")

# ======================================================
# RUN
# ======================================================
if __name__ == "__main__":
    main()
