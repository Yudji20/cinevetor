"""TMDB content recommender: SQL catalog, MiniLM embeddings and Chroma search."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sqlite3
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUTPUT = ROOT / "output"
COLLECTION_NAME = "tmdb_minilm_content_v1"


def prepare_catalog():
    with ZipFile(DATA / "tmdb.zip") as archive:
        with archive.open("tmdb_5000_movies.csv") as source:
            movies = pd.read_csv(source)
    source_count = len(movies)
    if movies["id"].duplicated().any():
        raise ValueError("O catálogo contém IDs duplicados.")
    for field in ("genres", "keywords"):
        movies[field + "_text"] = movies[field].map(
            lambda value: ", ".join(item["name"] for item in json.loads(value))
        )
    columns = ["id", "title", "overview", "genres_text", "keywords_text",
               "release_date", "runtime", "vote_average", "vote_count"]
    with sqlite3.connect(DATA / "catalogo.sqlite") as connection:
        movies[columns].to_sql("source_movies", connection, if_exists="replace", index=False)
        catalog = pd.read_sql_query((ROOT / "catalogo.sql").read_text(encoding="utf-8"), connection)
        catalog.to_sql("movies", connection, if_exists="replace", index=False)
        connection.execute("CREATE UNIQUE INDEX IF NOT EXISTS movie_id ON movies(id)")
    catalog = catalog.fillna({"release_date": "", "runtime": 0, "vote_average": 0, "vote_count": 0})
    catalog["text"] = ("Overview: " + catalog["overview"].str.strip()
                       + "\nGenres: " + catalog["genres_text"]
                       + "\nKeywords: " + catalog["keywords_text"])
    return catalog, source_count


def make_embeddings(catalog):
    model_info = json.loads((DATA / "model" / "source.json").read_text(encoding="utf-8"))
    identity = {"model": model_info, "max_tokens": 256, "pooling": "masked_mean_l2",
                "rows": catalog[["id", "text"]].to_dict("records")}
    fingerprint = sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    cache = DATA / "embeddings.npz"
    if cache.exists():
        with np.load(cache) as saved:
            if str(saved["fingerprint"]) == fingerprint:
                print("Reutilizando embeddings locais.", flush=True)
                return saved["vectors"].copy(), model_info, fingerprint

    import torch
    from transformers import AutoModel, AutoTokenizer

    torch.set_num_threads(min(8, max(1, (os.cpu_count() or 2) // 2)))
    tokenizer = AutoTokenizer.from_pretrained(DATA / "model", local_files_only=True)
    model = AutoModel.from_pretrained(DATA / "model", local_files_only=True, use_safetensors=True)
    model.eval()
    texts = catalog["text"].tolist()
    batches = []
    for start in range(0, len(texts), 32):
        tokens = tokenizer(texts[start:start + 32], padding=True, truncation=True,
                           max_length=256, return_tensors="pt")
        with torch.inference_mode():
            hidden = model(**tokens).last_hidden_state
            mask = tokens["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
            vectors = torch.nn.functional.normalize(pooled, p=2, dim=1)
        batches.append(vectors.cpu().numpy())
        if start % 320 == 0:
            print(f"Embeddings: {min(start + 32, len(texts))}/{len(texts)}", flush=True)
    embeddings = np.concatenate(batches).astype(np.float32)
    np.savez_compressed(cache, vectors=embeddings, fingerprint=fingerprint)
    return embeddings, model_info, fingerprint


def open_collection():
    import chromadb
    from chromadb.config import Settings

    client = chromadb.PersistentClient(path=str(DATA / "chroma"),
                                      settings=Settings(anonymized_telemetry=False))
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME, embedding_function=None,
        configuration={"hnsw": {"space": "cosine", "ef_search": 150}},
    )
    return client, collection


def build_neighbors(catalog, vectors, collection):
    identifiers = catalog["id"].astype(str).tolist()
    current = set(collection.get(include=[])["ids"])
    obsolete = current - set(identifiers)
    if obsolete:
        collection.delete(ids=sorted(obsolete))
    for start in range(0, len(catalog), 256):
        frame = catalog.iloc[start:start + 256]
        collection.upsert(ids=identifiers[start:start + 256],
                          embeddings=vectors[start:start + 256].tolist(),
                          documents=frame["text"].tolist(),
                          metadatas=[{"title": row.title, "year": str(row.release_date)[:4]}
                                     for row in frame.itertuples()])
    print(f"Banco vetorial: {collection.count()} filmes.", flush=True)
    neighbors = {}
    for start in range(0, len(catalog), 128):
        result = collection.query(query_embeddings=vectors[start:start + 128].tolist(),
                                  n_results=min(6, len(catalog)), include=["distances"])
        for offset, (ids, distances) in enumerate(zip(result["ids"], result["distances"])):
            movie_id = identifiers[start + offset]
            candidates = [(int(other), float(np.clip(1 - distance, -1, 1)))
                          for other, distance in zip(ids, distances) if other != movie_id]
            neighbors[movie_id] = sorted(candidates, key=lambda value: (-value[1], value[0]))[:5]
    return neighbors


def validate(catalog, vectors, neighbors):
    identifiers = catalog["id"].astype(int).tolist()
    id_to_index = {movie_id: index for index, movie_id in enumerate(identifiers)}
    if not np.isfinite(vectors).all() or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5):
        raise ValueError("Embeddings inválidos ou sem normalização.")
    for movie_id, candidates in neighbors.items():
        ids = [candidate[0] for candidate in candidates]
        scores = [candidate[1] for candidate in candidates]
        assert len(ids) == 5 and len(set(ids)) == 5 and int(movie_id) not in ids
        assert all(other in id_to_index for other in ids)
        assert np.isfinite(scores).all() and scores == sorted(scores, reverse=True)

    rng = np.random.default_rng(42)
    sample = rng.choice(len(catalog), size=min(50, len(catalog)), replace=False)
    recalls, max_error = [], 0.0
    for index in sample:
        exact_scores = vectors @ vectors[index]
        exact_scores[index] = -np.inf
        exact = set(np.argsort(-exact_scores)[:5].tolist())
        candidates = neighbors[str(identifiers[index])]
        retrieved = {id_to_index[other] for other, _ in candidates}
        recalls.append(len(exact & retrieved) / 5)
        for other, score in candidates:
            max_error = max(max_error, abs(score - float(exact_scores[id_to_index[other]])))
    assert max_error < 1e-4, "Pontuações do banco divergem do cosseno calculado diretamente."
    return {"checked_movies": len(neighbors), "exact_comparison_queries": len(sample),
            "ann_recall_at_5": float(np.mean(recalls)), "max_cosine_error": max_error,
            "note": "Verifica recuperação dos vetores. A relevância das recomendações exige avaliação humana."}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--filme", type=int, help="ID TMDB para consultar o banco já construído")
    args = parser.parse_args()
    if args.filme is not None:
        _, collection = open_collection()
        chosen = collection.get(ids=[str(args.filme)], include=["embeddings", "metadatas"])
        if not chosen["ids"]:
            parser.error("ID não encontrado. Construa o catálogo antes de consultar.")
        result = collection.query(query_embeddings=[chosen["embeddings"][0].tolist()],
                                  n_results=6, include=["metadatas", "distances"])
        print(f"Filme: {chosen['metadatas'][0]['title']}")
        for other, metadata, distance in zip(result["ids"][0], result["metadatas"][0], result["distances"][0]):
            if other != str(args.filme):
                print(f"{other}: {metadata['title']} ({metadata['year']}) | cosseno {1 - distance:.3f}")
        return

    OUTPUT.mkdir(parents=True, exist_ok=True)
    catalog, source_count = prepare_catalog()
    print(f"Catálogo: {len(catalog)}/{source_count} filmes com sinopse.", flush=True)
    vectors, model_info, fingerprint = make_embeddings(catalog)
    _, collection = open_collection()
    neighbors = build_neighbors(catalog, vectors, collection)
    validation = validate(catalog, vectors, neighbors)
    from sklearn.decomposition import PCA
    pca = PCA(n_components=2, svd_solver="full")
    coordinates = pca.fit_transform(vectors)
    movies = []
    for index, row in enumerate(catalog.itertuples()):
        movies.append({"id": int(row.id), "title": row.title, "year": str(row.release_date)[:4],
                       "overview": row.overview, "genres": row.genres_text.split(", ") if row.genres_text else [],
                       "keywords": row.keywords_text.split(", ") if row.keywords_text else [],
                       "runtime": int(row.runtime), "rating": float(row.vote_average),
                       "x": round(float(coordinates[index, 0]), 5),
                       "y": round(float(coordinates[index, 1]), 5)})
    payload = {"movies": movies, "neighbors": neighbors,
               "stats": {"source_count": source_count, "indexed_count": len(catalog),
                         "excluded_no_overview": source_count - len(catalog),
                         "dimensions": int(vectors.shape[1]), "model": model_info,
                         "fingerprint": fingerprint,
                         "projection_variance": float(pca.explained_variance_ratio_.sum()),
                         "validation": validation}}
    (OUTPUT / "recomendacoes.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    template = (ROOT / "interface.html").read_text(encoding="utf-8")
    serialized = json.dumps(payload, ensure_ascii=False).replace("<", "\\u003c")
    (OUTPUT / "cinevetor.html").write_text(template.replace("__CATALOG_DATA__", serialized), encoding="utf-8")
    (OUTPUT / "validacao.json").write_text(json.dumps(validation, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(validation, ensure_ascii=True, indent=2), flush=True)
    print(f"Interface: {OUTPUT / 'cinevetor.html'}", flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
