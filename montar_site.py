"""Build the static GitHub Pages site from the engine's computed results."""

import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent


def main():
    source = ROOT / "output" / "recomendacoes.json"
    if not source.exists():
        raise SystemExit("Execute motor.py antes de montar o site.")
    data = json.loads(source.read_text(encoding="utf-8"))
    ids = {movie["id"] for movie in data["movies"]}
    if len(ids) != len(data["movies"]) or len(ids) != len(data["neighbors"]):
        raise ValueError("Catálogo e recomendações inconsistentes.")
    for movie_id, recommendations in data["neighbors"].items():
        neighbors = [other for other, _ in recommendations]
        if (len(neighbors) != 5 or len(set(neighbors)) != 5
                or int(movie_id) in neighbors or any(other not in ids for other in neighbors)):
            raise ValueError(f"Recomendações inválidas para o filme {movie_id}.")
    template = (ROOT / "interface.html").read_text(encoding="utf-8")
    if template.count("__CATALOG_DATA__") != 1:
        raise ValueError("O template precisa conter um único marcador de dados.")
    serialized = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    destination = ROOT / "docs"
    destination.mkdir(exist_ok=True)
    (destination / "index.html").write_text(template.replace("__CATALOG_DATA__", serialized), encoding="utf-8")
    (destination / ".nojekyll").write_text("", encoding="utf-8")
    print(f"Site gerado: {destination / 'index.html'}")
    print(f"Catálogo validado: {len(ids)} filmes, cinco recomendações por filme.")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
