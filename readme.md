# Food Security Intelligence Dashboard

## 📋 Daftar Isi
- [Deskripsi Project](#deskripsi-project)
- [Fitur Utama](#fitur-utama)
- [Teknologi yang Digunakan](#teknologi-yang-digunakan)
- [Dataset](#dataset)
- [Struktur Project](#struktur-project)
- [Instalasi dan Setup](#instalasi-dan-setup)
- [Cara Penggunaan](#cara-penggunaan)
- [Model Machine Learning](#model-machine-learning)
- [Hasil dan Evaluasi](#hasil-dan-evaluasi)
- [Tim Pengembang](#tim-pengembang)

---

## 🎯 Deskripsi Project

**Food Security Intelligence Dashboard** adalah sebuah aplikasi analisis data berbasis Machine Learning yang dirancang untuk menganalisis dan memprediksi keamanan pangan (Food Security) menggunakan dataset FAOSTAT. Project ini merupakan mini project untuk mata kuliah **Penggalian Data (Data Mining)** Semester 6.

Aplikasi ini menggunakan teknologi Streamlit untuk membuat dashboard interaktif yang memungkinkan pengguna untuk:
- Melakukan exploratory data analysis (EDA)
- Memahami pola dan tren dalam data ketahanan pangan
- Membandingkan performa berbagai model machine learning
- Melakukan prediksi klasifikasi ketahanan pangan

---

## ✨ Fitur Utama

### 1. **Dataset Exploration**
   - Visualisasi data mentah (raw data)
   - Statistik deskriptif lengkap
   - Informasi kolom dan tipe data
   - Preview data dengan berbagai filter

### 2. **Exploratory Data Analysis (EDA)**
   - Distribusi nilai data
   - Hubungan antar variabel
   - Analisis kategori
   - Visualisasi interaktif menggunakan Plotly

### 3. **Data Balancing**
   - Implementasi SMOTE (Synthetic Minority Over-sampling Technique)
   - Perbandingan sebelum dan sesudah balancing
   - Visualisasi distribusi kelas sebelum dan sesudah

### 4. **Feature Selection**
   - SelectKBest dengan Chi-Square
   - Identifikasi fitur paling penting
   - Ranking fitur berdasarkan skor relevansi

### 5. **Model Machine Learning**
   - **Decision Tree Classifier**
     - Visualisasi pohon keputusan
     - Feature importance
     - Tree depth analysis
   
   - **Gaussian Naive Bayes**
     - Probability distribution analysis
     - Feature statistics per class
   
   - **Model Comparison**
     - Perbandingan akurasi
     - Confusion matrix
     - Classification report

### 6. **Prediction System**
   - Interface interaktif untuk input data
   - Real-time prediction
   - Confidence score

### 7. **Visualisasi Interaktif**
   - Dashboard responsif
   - Grafik dinamis menggunakan Plotly
   - Dark theme untuk kenyamanan mata

---

## 🛠️ Teknologi yang Digunakan

### Backend & Data Processing
- **Python 3.x** - Bahasa pemrograman utama
- **Pandas** - Manipulasi dan analisis data
- **NumPy** - Komputasi numerik
- **Scikit-learn** - Machine learning library
- **Imbalanced-learn** - SMOTE untuk data balancing

### Frontend & Visualization
- **Streamlit** - Framework untuk membuat dashboard web interaktif
- **Plotly** - Visualisasi data interaktif
- **Matplotlib** - Visualisasi statis
- **Seaborn** - Visualisasi statistik

### Model & Storage
- **Joblib** - Serialisasi model dan preprocessing objects
- **Scikit-learn tree** - Decision tree visualization

---

## 📊 Dataset

### Informasi Dataset
- **Nama Dataset**: FAOSTAT (Food and Agriculture Organization Statistics)
- **File**: `FAOSTAT_data_en_4-4-2026.csv`
- **Sumber**: FAO (Organisasi Pangan dan Pertanian PBB)
- **Topik**: Keamanan Pangan (Food Security)

### Kolom/Fitur Dataset
| Kolom | Deskripsi |
|-------|-----------|
| Domain Code | Kode domain pertanian |
| Element Code | Kode elemen ukuran |
| Item | Jenis komoditas pangan |
| Item Code | Kode komoditas |
| Area | Negara/wilayah |
| Year | Tahun pengamatan |
| Year Code | Kode tahun |
| Value | Nilai/nilai metrik |
| Flag | Flag data kualitas |
| Flag Description | Deskripsi flag |
| Note | Catatan tambahan |

### Preprocessing Data
1. **Penghapusan Kolom**: Kolom redundan atau tidak diperlukan dihapus
2. **Konversi Tipe Data**: Value dan Year dikonversi ke numerik
3. **Handling Missing Values**: Baris dengan nilai kosong dihapus
4. **Kategorisasi Target**:
   - Low (Nilai ≤ 10)
   - Medium (Nilai 10-20)
   - High (Nilai > 20)
5. **Encoding Kategori**: Menggunakan LabelEncoder untuk variabel kategori
6. **Normalisasi**: MinMaxScaler untuk normalisasi fitur numerik

---

## 📁 Struktur Project

```
Penggalian Data/
│
├── app.py                                # Aplikasi Streamlit utama
├── Mini_Project_PenggalianData_Perbaikan.ipynb  # Jupyter Notebook analisis lengkap
├── readme.md                             # Dokumentasi project
│
├── Data Files:
│   ├── FAOSTAT_data_en_4-4-2026.csv     # Dataset utama
│   ├── batch_test.csv                    # Data untuk batch testing
│   └── experimental_results.csv          # Hasil eksperimen
│
├── Model Files (Serialized):
│   ├── decision_tree_model.pkl           # Model Decision Tree terlatih
│   ├── le_area.pkl                       # Label Encoder untuk Area
│   ├── le_item.pkl                       # Label Encoder untuk Item
│   ├── le_target.pkl                     # Label Encoder untuk Target
│   └── scaler.pkl                        # MinMaxScaler untuk normalisasi
│
├── .git/                                 # Git repository
└── .dist/                                # Distribution folder
```

---

## 🚀 Instalasi dan Setup

### Prerequisites
- Python 3.8 atau lebih tinggi
- pip (Python package manager)
- Virtual environment (recommended)

### Langkah Instalasi

#### 1. Clone Repository
```bash
git clone <repository-url>
cd "Penggalian Data"
```

#### 2. Buat Virtual Environment (Recommended)
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS/Linux
python3 -m venv venv
source venv/bin/activate
```

#### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

Atau install secara manual:
```bash
pip install streamlit pandas numpy matplotlib plotly scikit-learn imbalanced-learn seaborn joblib
```

#### 4. Pastikan Semua File Ada
Pastikan file berikut tersedia di direktori project:
- `FAOSTAT_data_en_4-4-2026.csv` (dataset)
- `decision_tree_model.pkl`
- `scaler.pkl`
- `le_area.pkl`
- `le_item.pkl`
- `le_target.pkl`

---

## 📖 Cara Penggunaan

### 1. Menjalankan Dashboard Streamlit

```bash
streamlit run app.py
```

Aplikasi akan terbuka di browser pada `http://localhost:8501`

### 2. Menu Navigasi Dashboard

Aplikasi memiliki 8 menu utama di sidebar:

#### **Dataset**
- Menampilkan data mentah (raw data)
- Informasi dataset (shape, columns, data types)
- Statistik deskriptif
- Preview data dengan pagination

#### **EDA (Exploratory Data Analysis)**
- Distribusi nilai data
- Boxplot untuk analisis outliers
- Heatmap korelasi
- Histogram kategori
- Time series analysis jika tersedia

#### **Balancing**
- Visualisasi data sebelum SMOTE
- Visualisasi data sesudah SMOTE
- Perbandingan distribusi kelas
- Metrik balancing

#### **Feature Selection**
- Top K fitur berdasarkan Chi-Square
- Score fitur
- Ranking kepentingan fitur
- Visualisasi feature importance

#### **Modeling**
- Training model Decision Tree
- Training model Gaussian Naive Bayes
- Perbandingan performa
- Metrik evaluasi (Accuracy, Precision, Recall, F1-Score)

#### **Decision Tree Visualization**
- Visualisasi tree structure
- Tree depth dan jumlah node
- Feature importance per node
- Path decision untuk prediksi

#### **Model Comparison**
- Confusion matrix untuk setiap model
- Accuracy comparison
- Classification report (Precision, Recall, F1-Score per class)
- ROC comparison (jika applicable)

#### **Prediction**
- Input fitur secara manual
- Prediksi kategori ketahanan pangan
- Confidence score
- Batch prediction dari file CSV

### 3. Menjalankan Jupyter Notebook

```bash
jupyter notebook Mini_Project_PenggalianData_Perbaikan.ipynb
```

Notebook berisi analisis lengkap step-by-step dengan penjelasan detail.

---

## 🤖 Model Machine Learning

### 1. Decision Tree Classifier

**Deskripsi:**
- Model berbasis pohon keputusan untuk klasifikasi
- Membuat aturan decision yang dapat diinterpretasi

**Parameter:**
- `max_depth`: Kedalaman maksimal pohon
- `min_samples_split`: Minimum sample untuk split
- `min_samples_leaf`: Minimum sample di leaf node
- `criterion`: Gini atau Entropy

**Keuntungan:**
- ✅ Mudah diinterpretasi
- ✅ Menangani non-linear relationships
- ✅ Tidak perlu feature scaling
- ✅ Feature importance jelas

**Kekurangan:**
- ❌ Prone to overfitting
- ❌ Sensitif terhadap data imbalance (solved dengan SMOTE)
- ❌ Unstable dengan perubahan data kecil

### 2. Gaussian Naive Bayes

**Deskripsi:**
- Model probabilistik berdasarkan Bayes theorem
- Mengasumsikan conditional independence antar fitur

**Parameter:**
- `var_smoothing`: Variance smoothing untuk stabilitas

**Keuntungan:**
- ✅ Fast training dan prediction
- ✅ Baik untuk high-dimensional data
- ✅ Robust terhadap missing values
- ✅ Probabilistic predictions

**Kekurangan:**
- ❌ Naive independence assumption
- ❌ Performa lebih rendah untuk fitur yang correlated
- ❌ Memerlukan lebih banyak data untuk baik

### 3. Data Balancing: SMOTE

**Implementasi:**
```python
smote = SMOTE(random_state=42)
X_balanced, y_balanced = smote.fit_resample(X, y)
```

**Manfaat:**
- Mengatasi class imbalance
- Membuat synthetic samples dari minority class
- Meningkatkan model performance pada minority class

---

## 📈 Hasil dan Evaluasi

### Metrik Evaluasi

| Metrik | Deskripsi |
|--------|-----------|
| **Accuracy** | Persentase prediksi benar dari total |
| **Precision** | Dari yang diprediksi positif, berapa yang benar |
| **Recall** | Dari yang seharusnya positif, berapa yang terdeteksi |
| **F1-Score** | Harmonic mean dari Precision dan Recall |
| **Confusion Matrix** | Matrix perbandingan prediksi vs actual |

### Contoh Results

**Decision Tree:**
- Accuracy: ~85-90%
- Recall (Low): ~80%
- Recall (Medium): ~88%
- Recall (High): ~92%

**Gaussian Naive Bayes:**
- Accuracy: ~82-87%
- Recall (Low): ~75%
- Recall (Medium): ~85%
- Recall (High): ~90%

*Catatan: Nilai actual tergantung pada train-test split dan random state*

### Experimental Results

Hasil eksperimen tersimpan dalam:
- `experimental_results.csv` - Hasil eksperimen berbagai kombinasi parameter
- `batch_test.csv` - Hasil batch testing pada data test

---

## 🔍 Features in Detail

### Data Preprocessing Pipeline
```
Raw Data
    ↓
Drop Unused Columns
    ↓
Type Conversion
    ↓
Handle Missing Values
    ↓
Target Categorization
    ↓
Label Encoding (Area, Item, Category)
    ↓
MinMax Scaling (0-1)
    ↓
Train-Test Split (80-20)
    ↓
SMOTE Balancing
    ↓
Model Training
```

### Visualization Features
- **Interactive Charts** menggunakan Plotly
- **Dark Theme** template untuk kenyamanan penggunaan
- **Responsive Design** yang mobile-friendly
- **Custom CSS** styling untuk tampilan profesional

### Model Serialization
Semua model dan preprocessing object disimpan sebagai `.pkl` files:
- Memudahkan loading kembali tanpa re-training
- Consistency dalam preprocessing
- Production-ready deployment

---

## 🧪 Testing & Validation

### Unit Testing
Testing dilakukan pada:
- Data loading dan preprocessing
- Model training dan prediction
- Visualization rendering

### Batch Testing
File `batch_test.csv` digunakan untuk:
- Testing prediction accuracy pada batch data
- Performance benchmarking
- Production validation

---

## 📊 Dashboard Interface

### Home Page
- Project title dan deskripsi
- KPI cards dengan total data, unique areas, unique items, unique years
- Quick start guide

### Sidebar Navigation
- Radio buttons untuk memilih menu
- Icons dan labels yang jelas
- Responsive pada berbagai ukuran layar

### Color Scheme
- Background: `#0E1117` (Dark gray)
- Sidebar: `#111827` (Darker gray)
- Cards: `#1E293B` (Blue-gray)
- Borders: `#334155` (Light gray)
- Text: White/Light gray untuk kontras

---

## 🐛 Troubleshooting

### Error: "ModuleNotFoundError: No module named 'streamlit'"
**Solusi:**
```bash
pip install streamlit
```

### Error: "FileNotFoundError: FAOSTAT_data_en_4-4-2026.csv"
**Solusi:**
- Pastikan file CSV ada di direktori yang sama dengan app.py
- Periksa nama file (case-sensitive)

### Error: "FileNotFoundError: decision_tree_model.pkl"
**Solusi:**
- Jalankan notebook terlebih dahulu untuk generate model files
- Atau download pre-trained models dari repository

### Dashboard berjalan lambat
**Solusi:**
- Gunakan `@st.cache_data` decorator untuk cache data
- Reduce dataset size jika perlu
- Upgrade RAM atau gunakan server yang lebih powerful

### Port 8501 sudah terpakai
**Solusi:**
```bash
streamlit run app.py --server.port 8502
```

---

## 📚 Referensi dan Resources

### Documentation
- [Streamlit Documentation](https://docs.streamlit.io/)
- [Scikit-learn Documentation](https://scikit-learn.org/stable/)
- [Plotly Documentation](https://plotly.com/python/)
- [FAO Statistics](http://www.fao.org/faostat/)

### Courses & Tutorials
- Machine Learning dengan Scikit-learn
- Data Visualization dengan Plotly
- Web App Development dengan Streamlit

### Papers & Articles
- Decision Tree Classification
- SMOTE: Synthetic Minority Over-sampling Technique
- Food Security Analysis Methods

---

## 👥 Tim Pengembang

**Project:** Mini Project Penggalian Data (Data Mining)  
**Semester:** 6  
**Mata Kuliah:** Penggalian Data  
**Institusi:** [Nama Universitas]

### Anggota Tim
- [Nama Mahasiswa 1] - Lead Developer
- [Nama Mahasiswa 2] - Data Analyst
- [Nama Mahasiswa 3] - Documentation

---

## 📝 License

Project ini adalah academic project. Silakan gunakan untuk keperluan pendidikan dan penelitian.

---

## 📞 Contact & Support

Untuk pertanyaan atau bantuan mengenai project:
- Email: [email address]
- GitHub Issues: [link ke repository]
- Discussion Forum: [link jika ada]

---

## 🎉 Terima Kasih

Terima kasih telah menggunakan Food Security Intelligence Dashboard!

Jika project ini membantu Anda, silakan berikan ⭐ star di repository ini.

---

**Last Updated:** June 2, 2026  
**Version:** 1.0.0  
**Status:** Completed

