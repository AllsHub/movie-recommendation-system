# Laporan Proyek Machine Learning - Aldo Maretra Putra (aldomp7)

___

## Project Overview

Dalam era digital saat ini, platform *streaming* film dan media hiburan menyediakan ribuan hingga jutaan konten bagi pengguna. Namun, banyaknya pilihan ini sering kali menyebabkan fenomena *information overload*, di mana pengguna merasa kesulitan untuk memilih film yang sesuai dengan selera mereka di antara banyaknya opsi yang tersedia. Tanpa sistem yang cerdas, pengguna mungkin menghabiskan waktu lebih lama untuk mencari tontonan daripada menikmatinya.

Sistem rekomendasi hadir sebagai solusi untuk mengatasi masalah ini dengan memprediksi preferensi pengguna terhadap *item* tertentu. Riset menunjukkan bahwa pendekatan personalisasi yang efektif dapat meningkatkan kepuasan pengguna, keterlibatan (*engagement*), dan loyalitas terhadap platform. Proyek ini bertujuan untuk membangun sistem rekomendasi film menggunakan dua pendekatan utama: *Content-Based Filtering* (berbasis kesamaan genre) dan *Collaborative Filtering* (berbasis riwayat rating pengguna menggunakan Deep Learning).

Pentingnya proyek ini terletak pada kemampuannya untuk meningkatkan *user experience* dengan memberikan saran yang personal. Dengan algoritma yang tepat, sistem dapat merekomendasikan film yang memiliki kemiripan karakteristik dengan film favorit pengguna, maupun film yang disukai oleh pengguna lain dengan pola preferensi serupa.

**Referensi:**

F. Ricci, L. Rokach, and B. Shapira, "Introduction to Recommender Systems Handbook," in *Recommender Systems Handbook*, Springer, 2011, pp. 1-35.

P. Lops, M. de Gemmis, and G. Semeraro, "Content-based Recommender Systems: State of the Art and Trends," in *Recommender Systems Handbook*, Springer, 2011, pp. 73-105.

___

## Business Understanding

### Problem Statements
Berdasarkan latar belakang di atas, berikut adalah rincian masalah yang akan diselesaikan pada proyek ini:
1.  Bagaimana cara merekomendasikan film kepada pengguna berdasarkan kemiripan genre dengan film yang pernah disukai sebelumnya?
2.  Bagaimana cara memprediksi preferensi pengguna (rating) terhadap film yang belum pernah ditonton menggunakan data historis rating dari seluruh pengguna?

### Goals
Tujuan dari proyek ini adalah:
1.  Menghasilkan daftar rekomendasi film (*Top-N Recommendation*) yang memiliki kemiripan genre dengan film yang sedang dicari pengguna.
2.  Membangun model *Machine Learning* yang mampu memprediksi probabilitas ketertarikan pengguna terhadap film tertentu dengan tingkat kesalahan (*error*) yang rendah.

### Solution Statements
Untuk mencapai tujuan tersebut, digunakan dua pendekatan solusi berbeda:
1.  **Content-Based Filtering**: Menggunakan algoritma TF-IDF (*Term Frequency-Inverse Document Frequency*) untuk merepresentasikan fitur genre dan *Cosine Similarity* untuk menghitung derajat kesamaan antar film. Pendekatan ini menjawab pernyataan masalah pertama dengan fokus pada atribut item.
2.  **Collaborative Filtering (Deep Learning)**: Menggunakan model *Neural Network* (RecommenderNet) dengan lapisan *Embedding* untuk memetakan pengguna dan film ke dalam vektor ruang laten, serta mempelajari interaksi non-linear antara pengguna dan film untuk memprediksi rating. Pendekatan ini menjawab pernyataan masalah kedua dengan memanfaatkan interaksi *user-item*.

___

## Data Understanding

Dataset yang digunakan dalam proyek ini adalah **MovieLens Latest Small Dataset**. Dataset ini bersifat publik dan dikelola oleh GroupLens Research, sering digunakan sebagai standar (*benchmark*) untuk pengembangan sistem rekomendasi.

Sumber Dataset: https://files.grouplens.org/datasets/movielens/ml-latest-small.zip

### Informasi Data
Berdasarkan proses pemahaman data (*data understanding*), berikut adalah rincian dataset:
- **Jumlah Film:** 9.742 judul film (file `movies.csv`).
- **Jumlah Rating:** 100.836 data rating (file `ratings.csv`).
- **Kondisi Data:**
    - Dataset dalam kondisi **bersih**.
    - Tidak ditemukan adanya nilai kosong (*missing value*) pada seluruh fitur.
    - Tidak ditemukan adanya data duplikat, sehingga data siap digunakan langsung untuk pemodelan tanpa perlu proses penghapusan data (*dropping*).
    - Distribusi rating memiliki rentang skala **0.5 hingga 5.0** dengan inkremen 0.5.

### Variabel pada Dataset
Berikut adalah uraian variabel pada dataset yang digunakan:

**1. movies.csv**
- `movieId`: Unique ID untuk setiap film.
- `title`: Judul film (termasuk tahun rilis).
- `genres`: Kategori genre film (dipisahkan oleh tanda `|`), misal: *Adventure|Animation|Children*.

**2. ratings.csv**
- `userId`: Unique ID untuk pengguna.
- `movieId`: Unique ID untuk film (referensi ke `movies.csv`).
- `rating`: Penilaian bintang yang diberikan pengguna (skala 0.5 - 5.0).
- `timestamp`: Waktu ketika rating diberikan (format numerik).

### Exploratory Data Analysis (EDA)
Tahap ini dilakukan untuk memahami karakteristik data melalui visualisasi.

**1. Distribusi Genre Film**
Visualisasi dilakukan untuk melihat genre yang paling dominan dalam database.

<img src="ml-latest-small/output1.png" alt="1" width="1000"/>

Berdasarkan visualisasi, genre seperti *Drama* dan *Comedy* merupakan genre yang paling banyak muncul dalam database film, menunjukkan ketersediaan konten yang melimpah pada kategori tersebut.

**2. Distribusi Rating Pengguna**
Melihat bagaimana sebaran pengguna dalam memberikan penilaian.

<img src="ml-latest-small/output2.png" alt="2" width="1000"/>

Mayoritas pengguna cenderung memberikan rating di sekitar angka 3.0 hingga 4.0. Hal ini menunjukkan kecenderungan pengguna memberikan nilai netral hingga positif, dan jarang memberikan nilai ekstrem rendah (0.5 atau 1.0).

___

## Data Preparation

Tahapan data preparation dilakukan secara berurutan untuk memastikan data siap diproses oleh model.

### 1. TF-IDF Vectorization (Untuk Content-Based)
- **Proses:** Menggunakan `TfidfVectorizer` dari library Scikit-learn pada kolom `genres`.
- **Alasan:** Data genre dalam bentuk teks mentah (contoh: "Adventure|Animation") perlu dikonversi menjadi representasi numerik (matriks) agar mesin dapat menghitung kemiripan antar teks tersebut. TF-IDF memberikan bobot pada kata yang unik/spesifik pada dokumen tertentu.

### 2. Encoding (Untuk Collaborative Filtering)
- **Proses:** Mengubah `userId` dan `movieId` menjadi indeks integer berurutan (`0` sampai `N-1`).
- **Alasan:** Model *Deep Learning* (Embedding Layer) membutuhkan input berupa integer indeks yang kontinu untuk membuat tabel lookup embedding, bukan ID acak atau non-sekuensial dari database asli.

### 3. Normalisasi Target (Untuk Collaborative Filtering)
- **Proses:** Mengubah nilai `rating` (skala 0.5 - 5.0) menjadi rentang 0 sampai 1 menggunakan rumus Min-Max.
- **Alasan:** Membantu proses konvergensi model Neural Network agar lebih cepat dan stabil saat menggunakan fungsi aktivasi *Sigmoid* di lapisan output yang memiliki rentang output 0 hingga 1.

### 4. Train-Test Split (Untuk Collaborative Filtering)
- **Proses:** Membagi data menjadi 80% data latih (*training*) dan 20% data validasi (*validation*) secara acak.
- **Alasan:** Untuk mengevaluasi performa model pada data yang belum pernah dilihat sebelumnya (*unseen data*) dan mencegah *overfitting* (model menghapal data latih).

___

## Modeling

Pada tahap ini, dikembangkan dua model sistem rekomendasi untuk menyelesaikan permasalahan yang berbeda.

### 1. Model 1: Content-Based Filtering
Model ini bekerja dengan merekomendasikan item yang mirip dengan item yang disukai pengguna di masa lalu.
- **Algoritma:** TF-IDF Vectorizer dan Cosine Similarity.
- **Cara Kerja:** Sistem menghitung skor kemiripan (*similarity score*) antara film berdasarkan vektor genre mereka menggunakan Cosine Similarity. Semakin kecil sudut antar vektor (nilai mendekati 1), semakin mirip kedua film tersebut.
- **Output:** Menampilkan Top-N film yang memiliki skor similarity tertinggi dengan film input (contoh: "Toy Story (1995)").

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>title</th>
      <th>genres</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>The Good Dinosaur (2015)</td>
      <td>Adventure|Animation|Children|Comedy|Fantasy</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Adventures of Rocky and Bullwinkle, The (2000)</td>
      <td>Adventure|Animation|Children|Comedy|Fantasy</td>
    </tr>
    <tr>
      <th>2</th>
      <td>Moana (2016)</td>
      <td>Adventure|Animation|Children|Comedy|Fantasy</td>
    </tr>
    <tr>
      <th>3</th>
      <td>Wild, The (2006)</td>
      <td>Adventure|Animation|Children|Comedy|Fantasy</td>
    </tr>
    <tr>
      <th>4</th>
      <td>Emperor's New Groove, The (2000)</td>
      <td>Adventure|Animation|Children|Comedy|Fantasy</td>
    </tr>
  </tbody>
</table>
</div>

**Kelebihan:**
- Mampu merekomendasikan item baru (*no cold-start for items*) selama item tersebut memiliki deskripsi (genre).
- Transparan, karena rekomendasi didasarkan pada fitur konten yang jelas (misal: karena sama-sama film animasi).

**Kekurangan:**
- Terbatas pada rekomendasi yang "itu-itu saja" (*lack of serendipity*). Sistem tidak bisa merekomendasikan genre yang belum pernah ditonton pengguna.
- Tidak memanfaatkan data penilaian dari pengguna lain, sehingga kualitas film tidak diperhitungkan.

### 2. Model 2: Collaborative Filtering (RecommenderNet)
Model ini menggunakan pendekatan *Deep Learning* untuk memprediksi rating yang mungkin diberikan pengguna terhadap sebuah film.
- **Arsitektur Model:** Menggunakan kelas `RecommenderNet` (subclass `tf.keras.Model`).
    - **Embedding Layers:** Mempelajari representasi vektor untuk User dan Movie (dimensi embedding = 50).
    - **Dot Product:** Menghitung kecocokan antara vektor User dan vektor Movie.
    - **Bias:** Menambahkan bias untuk setiap user (kecenderungan pelit/murah hati) dan movie (popularitas global).
    - **Activation:** Menggunakan *Sigmoid* untuk menghasilkan output dalam rentang 0-1.
- **Optimizer:** Adam (Learning rate 0.001).
- **Loss Function:** Binary Crossentropy.
- **Output:** Top-10 rekomendasi film untuk *User ID* tertentu yang belum pernah ditonton, diurutkan berdasarkan prediksi rating tertinggi.

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>title</th>
      <th>genres</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>602</th>
      <td>Dr. Strangelove or: How I Learned to Stop Worr...</td>
      <td>Comedy|War</td>
    </tr>
    <tr>
      <th>659</th>
      <td>Godfather, The (1972)</td>
      <td>Crime|Drama</td>
    </tr>
    <tr>
      <th>686</th>
      <td>Rear Window (1954)</td>
      <td>Mystery|Thriller</td>
    </tr>
    <tr>
      <th>694</th>
      <td>Casablanca (1942)</td>
      <td>Drama|Romance</td>
    </tr>
    <tr>
      <th>796</th>
      <td>Secrets &amp; Lies (1996)</td>
      <td>Drama</td>
    </tr>
    <tr>
      <th>900</th>
      <td>Raiders of the Lost Ark (Indiana Jones and the...</td>
      <td>Action|Adventure</td>
    </tr>
    <tr>
      <th>914</th>
      <td>Goodfellas (1990)</td>
      <td>Crime|Drama</td>
    </tr>
    <tr>
      <th>982</th>
      <td>High Noon (1952)</td>
      <td>Drama|Western</td>
    </tr>
    <tr>
      <th>2593</th>
      <td>Hustler, The (1961)</td>
      <td>Drama</td>
    </tr>
    <tr>
      <th>9071</th>
      <td>Spotlight (2015)</td>
      <td>Thriller</td>
    </tr>
  </tbody>
</table>
</div>

**Kelebihan:**
- Mampu memberikan rekomendasi yang lebih personal dan menemukan pola tersembunyi (*latent features*) antara user dan item.
- Dapat memberikan rekomendasi lintas-genre (*serendipity*) berdasarkan pola pengguna lain yang mirip.

**Kekurangan:**
- Masalah *Cold Start* untuk pengguna baru (user yang belum pernah memberi rating tidak bisa diberi rekomendasi akurat).
- Komputasi lebih berat dibandingkan metode sederhana karena melibatkan proses *training* Neural Network.

___

## Evaluation

Evaluasi dilakukan menggunakan dua metrik berbeda sesuai dengan jenis pendekatan yang digunakan, yaitu **Precision@K** untuk *Content-Based Filtering* dan **RMSE/AUC** untuk *Collaborative Filtering*.

### 1. Evaluasi Content-Based Filtering (Precision@K)
Mengingat pendekatan ini merekomendasikan film berdasarkan kemiripan genre, evaluasi dilakukan secara manual dengan mengukur tingkat relevansi genre dari daftar rekomendasi yang dihasilkan. Metrik yang digunakan adalah **Precision**.

Precision mengukur rasio prediksi benar positif dibandingkan dengan keseluruhan hasil prediksi positif. Dalam konteks sistem rekomendasi, precision adalah seberapa banyak *item* yang relevan dari sekian *item* yang direkomendasikan.

**Formula Precision:**
$$Precision = \frac{\text{Jumlah Item Rekomendasi yang Relevan}}{\text{Jumlah Item yang Direkomendasikan}}$$

**Hasil Evaluasi:**
Pengujian dilakukan pada film *"Toy Story (1995)"* yang memiliki genre *Adventure, Animation, Children, Comedy, Fantasy*. Relevansi ditentukan jika film rekomendasi memiliki setidaknya satu genre yang sama dengan film input.

Berikut adalah hasil evaluasi terhadap Top-5 rekomendasi:

**Tabel 2. Evaluasi Relevansi Rekomendasi (Precision@5)**

| Judul Film Rekomendasi | Genre | Relevan? |
| :--- | :--- | :---: |
| The Good Dinosaur (2015) | Adventure\|Animation\|Children\|Comedy\|Fantasy | **Ya** |
| Adventures of Rocky and Bullwinkle, The (2000) | Adventure\|Animation\|Children\|Comedy\|Fantasy | **Ya** |
| Moana (2016) | Adventure\|Animation\|Children\|Comedy\|Fantasy | **Ya** |
| Wild, The (2006) | Adventure\|Animation\|Children\|Comedy\|Fantasy | **Ya** |
| Emperor's New Groove, The (2000) | Adventure\|Animation\|Children\|Comedy\|Fantasy | **Ya** |

**Perhitungan:**
- **Jumlah rekomendasi (K):** 5 film.
- **Jumlah rekomendasi relevan:** 5 film.
- **Precision Score:**
  $$Precision@5 = \frac{5}{5} = 1.0 \text{ atau } 100\%$$

Hal ini menunjukkan bahwa model *Content-Based Filtering* memiliki kemampuan yang sangat baik dalam merekomendasikan film yang memiliki kemiripan genre.

### 2. Evaluasi Collaborative Filtering (Metrik Error & Klasifikasi)
Untuk model *Deep Learning*, evaluasi dilakukan menggunakan metrik **Root Mean Squared Error (RMSE)** untuk mengukur akurasi prediksi rating, dan **ROC-AUC** untuk melihat performa klasifikasi.

#### a. Root Mean Squared Error (RMSE)
RMSE digunakan untuk mengukur tingkat kesalahan prediksi rating model terhadap rating asli.
**Formula RMSE:**
$$RMSE = \sqrt{\frac{1}{N} \sum_{i=1}^{N} (y_i - \hat{y}_i)^2}$$
*(Keterangan: $y_i$ adalah rating asli, $\hat{y}_i$ adalah prediksi)*

**Hasil:**
Berdasarkan plot metrik pelatihan, model mencapai nilai RMSE sekitar **0.19 - 0.20** pada data validasi. Nilai yang rendah ini menunjukkan bahwa rata-rata kesalahan prediksi model sangat kecil (kurang dari 0.2 skala rating terstandarisasi).

#### b. ROC-AUC (Area Under Curve)
Digunakan untuk mengevaluasi kemampuan model membedakan film yang disukai (rating tinggi) dan tidak disukai.
**Hasil:**
Model menghasilkan nilai **AUC ~0.772**, yang mengindikasikan performa klasifikasi yang cukup baik.

<img src="ml-latest-small/output.png" alt="0" width="1000"/>

### Kesimpulan dan Implikasi terhadap Business Understanding

Berdasarkan hasil eksperimen dan evaluasi model, proyek ini telah berhasil membangun sistem rekomendasi yang efektif menggunakan dua pendekatan: *Content-Based Filtering* dan *Collaborative Filtering*. Hasil empiris memberikan jawaban konklusif terhadap rumusan masalah yang diajukan pada tahap *Business Understanding*:

**1. Implikasi Rekomendasi Berbasis Konten**
Sistem berhasil merekomendasikan film berdasarkan kemiripan genre menggunakan algoritma **TF-IDF** dan **Cosine Similarity**.
-   **Hasil:** Evaluasi menggunakan metrik **Precision@5** menunjukkan skor **1.0 (100%)**, yang berarti sistem mampu memberikan rekomendasi yang sepenuhnya relevan (memiliki kesamaan genre) dengan film referensi pengguna.
-   **Implikasi:** Fitur ini menjawab kebutuhan pengguna yang ingin mencari tontonan serupa ("*More like this*") secara instan tanpa perlu mempedulikan rating pengguna lain, sehingga efektif mengatasi masalah *cold-start* pada item baru yang belum memiliki rating.

**2. Implikasi Prediksi Preferensi Pengguna**
Model *Deep Learning* (**RecommenderNet**) terbukti mampu memprediksi ketertarikan pengguna terhadap film yang belum pernah ditonton.
-   **Hasil:** Evaluasi menunjukkan performa yang stabil dengan **RMSE** yang rendah (sekitar **0.19 - 0.20**) dan dengan nilai **AUC 0.772**.
-   **Implikasi:** Nilai AUC ini menunjukkan bahwa sistem memiliki probabilitas yang cukup baik dalam membedakan mana film yang akan disukai pengguna dan mana yang tidak. Hal ini memungkinkan platform untuk menyajikan rekomendasi yang sangat personal di halaman utama pengguna (*personalized homepage*), yang berpotensi meningkatkan *engagement* dan durasi tonton.

**3. Ketercapaian Goals dan Dampak Bisnis**
Seluruh tujuan proyek (*project goals*) telah terpenuhi:
-   Daftar rekomendasi film (*Top-N*) berhasil dihasilkan oleh kedua model.
-   Tingkat kesalahan prediksi (*error*) berhasil diminimalisir seiring bertambahnya *epoch* pelatihan.
-   **Dampak Bisnis:** Dengan menggabungkan kedua pendekatan ini, platform streaming dapat mengatasi masalah *information overload*. Pengguna tidak lagi menghabiskan waktu lama untuk memilih film, karena sistem secara cerdas menyaring ribuan konten menjadi segelintir rekomendasi yang relevan, baik berdasarkan genre favorit maupun pola preferensi tersembunyi.

___

## Referensi

F. Ricci, L. Rokach, and B. Shapira, "Introduction to Recommender Systems Handbook," in *Recommender Systems Handbook*, Springer, 2011, pp. 1-35.

P. Lops, M. de Gemmis, and G. Semeraro, "Content-based Recommender Systems: State of the Art and Trends," in *Recommender Systems Handbook*, Springer, 2011, pp. 73-105.