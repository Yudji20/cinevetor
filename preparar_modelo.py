"""Download the public encoder with verified HTTPS into the project directory."""

import json
from pathlib import Path
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parent
MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_DIR = ROOT / "data" / "model"


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    manifest = MODEL_DIR / "source.json"
    if manifest.exists():
        revision = json.loads(manifest.read_text(encoding="utf-8"))["revision"]
    else:
        with urlopen(f"https://huggingface.co/api/models/{MODEL_ID}", timeout=60) as response:
            revision = json.load(response)["sha"]
        manifest.write_text(json.dumps({"model": MODEL_ID, "revision": revision}, indent=2), encoding="utf-8")
    files = ("config.json", "tokenizer_config.json", "special_tokens_map.json",
             "tokenizer.json", "vocab.txt", "model.safetensors")
    for filename in files:
        target = MODEL_DIR / filename
        if target.exists():
            continue
        print(f"Baixando {filename}...", flush=True)
        partial = MODEL_DIR / (filename + ".part")
        with urlopen(f"https://huggingface.co/{MODEL_ID}/resolve/{revision}/{filename}", timeout=90) as response:
            with partial.open("wb") as out:
                while chunk := response.read(1024 * 1024):
                    out.write(chunk)
        partial.replace(target)
    print(f"Modelo pronto: {MODEL_DIR}", flush=True)


if __name__ == "__main__":
    main()
