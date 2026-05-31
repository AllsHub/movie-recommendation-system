# 🎬 Movie Recommendation System

![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-FF6F00?logo=tensorflow&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikit-learn&logoColor=white)
![Recsys](https://img.shields.io/badge/Task-Recommender%20Systems-8957e5)
![License](https://img.shields.io/badge/License-MIT-green.svg)

Two complementary recommender approaches built on the **MovieLens** dataset (9,742 movies / 100,836 ratings).

## Approaches
1. **Content-Based Filtering** — **TF-IDF** over movie genres + **cosine similarity** to return Top-N films similar to a given title.
2. **Collaborative Filtering** — a neural **RecommenderNet** with user/movie **embeddings** that learns latent interactions to predict ratings.

## Tech Stack
`TensorFlow` · `Keras` · `scikit-learn` · `Pandas` · `NumPy`

## Run
```bash
pip install -r requirements.txt
jupyter notebook movie_recommender.ipynb
```

> The large `ratings.csv` is excluded; download MovieLens (ml-latest-small) and place it under `ml-latest-small/`.

## 👤 Author

**Aldo Maretra Putra** — Astronomy student & ML practitioner
📧 aldomaretraputra7@gmail.com · 🤗 [aldomrtr](https://huggingface.co/aldomrtr) · 🐙 [AllsHub](https://github.com/AllsHub)
