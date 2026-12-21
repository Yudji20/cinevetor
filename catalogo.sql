-- Cada filme precisa de uma sinopse para participar da busca por conteúdo.
SELECT id, title, overview, genres_text, keywords_text,
       release_date, runtime, vote_average, vote_count
FROM source_movies
WHERE overview IS NOT NULL AND LENGTH(TRIM(overview)) > 0
ORDER BY rowid;
