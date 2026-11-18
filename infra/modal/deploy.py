"""DetectivIA on Modal: the game API and its Ollama models in one GPU container.

    uvx modal run infra/modal/deploy.py::pull_models    # once: models into the Volume (CPU only)
    DETECTIVIA_CORS_ORIGINS=https://<your-site>.pages.dev uvx modal deploy infra/modal/deploy.py

One container (max_containers=1) serves every player: requests are async and share the GPU
through Ollama, which answers a few of them in parallel (OLLAMA_NUM_PARALLEL). Games are
kept in that container's memory, so a game ends when it scales down after scaledown_window
seconds without requests. Generated cases, the played-games record and the difficulty
learner live in the ``detectivia-data`` Volume; the model weights in ``detectivia-ollama``.

A T4 has 16 GB. mistral-nemo (7 GB, characters, classifier, judge, case writer) and
qwen3:14b (9 GB, case checker, only while a case is written) run one at a time, as locally
(OLLAMA_MAX_LOADED_MODELS=1). If they ever stop fitting, change GPU to "L4" (24 GB).
"""

from __future__ import annotations

import os
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path

import modal

APP_NAME = "detectivia"
GPU = "T4"
OLLAMA_VERSION = "0.40.13"
NPC_MODEL = "mistral-nemo"
CHECKER_MODEL = "qwen3:14b"
MODELS = (NPC_MODEL, CHECKER_MODEL)
NUM_CTX = 8192

ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = "/models"
DATA_DIR = "/data"
SEED_DIR = "/app/seed"
OLLAMA_URL = "http://127.0.0.1:11434"

# Same settings as infra/ollama/serve.sh and .env.example, for a 16 GB GPU.
OLLAMA_ENV = {
    "OLLAMA_MODELS": MODELS_DIR,
    "OLLAMA_HOST": "127.0.0.1:11434",
    "OLLAMA_CONTEXT_LENGTH": str(NUM_CTX),
    "OLLAMA_FLASH_ATTENTION": "1",
    "OLLAMA_KV_CACHE_TYPE": "q8_0",
    "OLLAMA_KEEP_ALIVE": "-1",  # loaded for the life of the container
    "OLLAMA_NUM_PARALLEL": "4",  # players' turns answered together
    "OLLAMA_MAX_LOADED_MODELS": "1",
}
APP_ENV = {
    "DETECTIVIA_DATA_DIR": DATA_DIR,
    "DETECTIVIA_LLM__PROVIDER": "ollama",
    "DETECTIVIA_LLM__MODEL": NPC_MODEL,
    "DETECTIVIA_LLM__BASE_URL": OLLAMA_URL,
    "DETECTIVIA_LLM__NUM_CTX": str(NUM_CTX),
    "DETECTIVIA_LLM__MAX_TOKENS": "1024",
    "DETECTIVIA_LLM__TIMEOUT_S": "180",
    "DETECTIVIA_LLM_PROFILES": (
        '{"npc": {"temperature": 0.8, "top_p": 0.9}, "classifier": {"temperature": 0.0}, '
        '"judge": {"temperature": 0.0}, "case_generator": {"temperature": 0.75, "timeout_s": 240}, '
        f'"case_checker": {{"model": "{CHECKER_MODEL}", "thinking": false, "temperature": 0.2, '
        '"timeout_s": 600}}'
    ),
    # The page's address on Cloudflare Pages (comma-separated), read when you deploy.
    "DETECTIVIA_CORS_ORIGINS": os.environ.get("DETECTIVIA_CORS_ORIGINS", ""),
}

_IGNORE = ["**/__pycache__", "**/.venv", "**/*.egg-info", "**/.pytest_cache", "tests"]
_MANIFESTS = [
    "pyproject.toml",
    "uv.lock",
    ".python-version",
    "packages/core/pyproject.toml",
    "backend/pyproject.toml",
    "workers/pyproject.toml",
    "training/pyproject.toml",
]

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("curl", "ca-certificates", "zstd")
    .run_commands(f"curl -fsSL https://ollama.com/install.sh | OLLAMA_VERSION={OLLAMA_VERSION} sh")
    .pip_install("uv==0.9.4")
)
# Dependencies first, from the lock file, so a code change does not reinstall them.
for manifest in _MANIFESTS:
    image = image.add_local_file(ROOT / manifest, f"/app/{manifest}", copy=True)
image = image.run_commands(
    "cd /app && uv export --frozen --no-dev --no-hashes --package detectivia-backend "
    "--no-emit-workspace -o /tmp/requirements.txt",
    "uv pip install --system -r /tmp/requirements.txt",
)
for member in ("packages/core", "workers", "backend"):
    image = image.add_local_dir(ROOT / member, f"/app/{member}", copy=True, ignore=_IGNORE)
image = (
    image.run_commands(
        "cd /app && uv pip install --system --no-deps ./packages/core ./workers ./backend"
    )
    .env(OLLAMA_ENV)
    # The cases in the repository, copied into the data Volume when missing.
    .add_local_dir(ROOT / "data" / "cases", f"{SEED_DIR}/cases")
)

app = modal.App(APP_NAME, image=image)
models_volume = modal.Volume.from_name("detectivia-ollama", create_if_missing=True)
data_volume = modal.Volume.from_name("detectivia-data", create_if_missing=True)


# --- Ollama -------------------------------------------------------------------------------


def _start_ollama() -> subprocess.Popen[bytes]:
    server = subprocess.Popen(["ollama", "serve"])
    for _ in range(120):
        try:
            urllib.request.urlopen(f"{OLLAMA_URL}/api/version", timeout=2)
            return server
        except OSError:
            time.sleep(0.5)
    server.kill()
    raise RuntimeError("Ollama did not start")


def _pull_missing() -> bool:
    """Download the models the Volume does not have yet. True if any was downloaded."""
    have = subprocess.run(["ollama", "list"], capture_output=True, text=True, check=True).stdout
    names = {line.split()[0] for line in have.splitlines()[1:] if line.strip()}
    missing = [m for m in MODELS if m not in names and f"{m}:latest" not in names]
    for model in missing:
        subprocess.run(["ollama", "pull", model], check=True)
    return bool(missing)


@app.function(volumes={MODELS_DIR: models_volume}, timeout=3600, cpu=2.0)
def pull_models() -> None:
    """Fill the model Volume once, without a GPU, so the first player does not wait for it."""
    server = _start_ollama()
    try:
        if _pull_missing():
            models_volume.commit()
        print(subprocess.run(["ollama", "list"], capture_output=True, text=True).stdout)
    finally:
        server.terminate()


# --- the game -----------------------------------------------------------------------------


@app.cls(
    gpu=GPU,
    env=APP_ENV,
    volumes={MODELS_DIR: models_volume, DATA_DIR: data_volume},
    cpu=2.0,
    memory=8192,
    scaledown_window=300,
    max_containers=1,
    timeout=600,
    # Generous: the first start ever pulls the models if pull_models was not run.
    startup_timeout=1800,
)
@modal.concurrent(max_inputs=32)
class Server:
    @modal.enter()
    def start(self) -> None:
        """Once per container: Ollama up, the characters' model on the GPU, the data seeded."""
        self.ollama = _start_ollama()
        if _pull_missing():
            models_volume.commit()
        # Load with the context size the app asks for, or the first turn reloads it.
        warm = urllib.request.Request(
            f"{OLLAMA_URL}/api/generate",
            data=(
                f'{{"model": "{NPC_MODEL}", "keep_alive": -1, "options": {{"num_ctx": {NUM_CTX}}}}}'
            ).encode(),
            headers={"Content-Type": "application/json"},
        )
        urllib.request.urlopen(warm, timeout=600).read()

        cases = Path(DATA_DIR) / "cases"
        cases.mkdir(parents=True, exist_ok=True)
        for seed in Path(SEED_DIR, "cases").glob("*.json"):
            if not (cases / seed.name).exists():
                shutil.copy2(seed, cases / seed.name)

    @modal.exit()
    def stop(self) -> None:
        data_volume.commit()
        self.ollama.terminate()

    @modal.asgi_app()
    def web(self):  # type: ignore[no-untyped-def]
        # Imported here: DETECTIVIA_DATA_DIR is read when the module loads.
        from detectivia_backend.main import app as api

        return api
