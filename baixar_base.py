"""Download the public TMDB 5000 snapshot without extracting its files."""

from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile, is_zipfile


ROOT = Path(__file__).resolve().parent
TARGET = ROOT / "data" / "tmdb.zip"
URL = "https://www.kaggle.com/api/v1/datasets/download/tmdb/tmdb-movie-metadata"


def validate_archive(path):
    if not is_zipfile(path):
        raise ValueError("A resposta não é um ZIP. Baixe a base na página do Kaggle e salve em data/tmdb.zip.")
    with ZipFile(path) as archive:
        if "tmdb_5000_movies.csv" not in archive.namelist():
            raise ValueError("O ZIP não contém tmdb_5000_movies.csv.")


def main():
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    if TARGET.exists():
        validate_archive(TARGET)
        print("Base TMDB já disponível em data/tmdb.zip.")
        return
    partial = TARGET.with_suffix(".zip.part")
    with urlopen(URL, timeout=90) as response, partial.open("wb") as destination:
        while chunk := response.read(1024 * 1024):
            destination.write(chunk)
    validate_archive(partial)
    partial.replace(TARGET)
    print("Base TMDB salva em data/tmdb.zip.")


if __name__ == "__main__":
    main()
