import pandas as pd
import os


def normalisasi_data():
    # === Lokasi file input/output ===
    input_path = os.path.join("data", "data.xlsx")
    output_dir = "normalisasi"
    output_path = os.path.join(output_dir, "data_normalisasi.xlsx")

    # Pastikan file input ada
    if not os.path.exists(input_path):
        raise FileNotFoundError(
            f"File data.xlsx pada folder data tidak ditemukan di: {input_path}"
        )

    # Membaca file Excel
    df = pd.read_excel(input_path)

    # === Proses Normalisasi ===
    def hitung_label(row):
        ips1 = float(row["IPS1"])
        ips2 = float(row["IPS2"])

        rata = (ips1 + ips2) / 2
        normalisasi_rata = rata / 4  # normalisasi skala 0–1

        selisih_nilai = ips2 - ips1
        status = (selisih_nilai + 4) / 8  # normalisasi selisih skala 0–1

        # Penentuan label kecocokan
        if rata >= 3 and selisih_nilai > 0.10:
            label = 0.8  # sangat cocok
        elif rata >= 3 and selisih_nilai <= 0.10:
            label = 0.6  # cocok
        elif 2 <= rata < 3 and selisih_nilai > 0.10:
            label = 0.4  # meragukan
        elif 2 <= rata < 3 and selisih_nilai <= 0.10:
            label = 0.2  # tidak cocok
        else:
            label = 0.0  # sangat tidak cocok

        return pd.Series([
            rata,
            selisih_nilai,
            normalisasi_rata,
            status,
            label
        ])

    # Hitung kolom tambahan
    df[[
        "rata_rata",
        "selisih_nilai",
        "normalisasi_rata_rata",
        "status",
        "label_kecocokan"
    ]] = df.apply(hitung_label, axis=1)

    # Keterangan status
    def status_category(x):
        if x > 0.10:
            return "naik"
        elif x >= -0.10:
            return "stabil"
        else:
            return "turun"

    # Keterangan label
    def label_category(x):
        if x >= 0.8:
            return "sangat cocok"
        elif x >= 0.6:
            return "cocok"
        elif x >= 0.4:
            return "meragukan"
        elif x >= 0.2:
            return "tidak cocok"
        else:
            return "sangat tidak cocok"

    df["keterangan_status"] = df["selisih_nilai"].apply(status_category)
    df["keterangan_label"] = df["label_kecocokan"].apply(label_category)

    # Simpan hasil
    os.makedirs(output_dir, exist_ok=True)
    df.to_excel(output_path, index=False)

    print(f"Data normalisasi berhasil disimpan di: {output_path}")
    return output_path


if __name__ == "__main__":
    normalisasi_data()
