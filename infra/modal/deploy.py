"""DetectivIA on Modal: the game API and its model, served by vLLM, in one GPU container.

    uvx modal run infra/modal/deploy.py::download_model     # once: weights into a Volume (CPU)
    DETECTIVIA_CORS_ORIGINS=https://<your-site>.pages.dev uvx modal deploy infra/modal/deploy.py
    uvx modal run infra/modal/deploy.py::casegen --args "bench -n 4"   # casegen on the real model

One model plays every role: Qwen3.8-27B (official FP8 build) on an L40S (48 GB; FP8 runs
natively on Ada). Thinking is off for every role, the case writer and checker included,
so a case is generated in about 5 minutes (with thinking it took over half an hour on this
GPU); MTP speculative decoding is on by default. vLLM runs next to the API on localhost,
not behind its own web endpoint: Modal answers a web request that takes longer than 150 s
with a redirect, and a case-generation call can take longer than that.

One container (max_containers=1) serves every player: requests are async and vLLM batches
them. Games are kept in that container's memory, so a game ends when it scales down after
scaledown_window seconds without requests. Generated cases, the played-games record and the
difficulty learner live in the ``detectivia-data`` Volume; the weights in ``detectivia-hf``;
vLLM's compiled kernels in ``detectivia-vllm-cache`` (later starts skip the compile).
"""

from __future__ import annotations

import base64
import json
import os
import shlex
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path

import modal

APP_NAME = "detectivia"
GPU = "L40S"
VLLM_VERSION = "0.33.0"
MODEL_REPO = "Qwen/Qwen3.8-27B-FP8"
MODEL_NAME = "qwen3.8-27b"  # what the app asks vLLM for
MAX_MODEL_LEN = 32768
# Extra `vllm serve` flags, read when you deploy. By default MTP speculative decoding: the
# model's own multi-token-prediction head drafts 3 tokens, ~2.5 accepted per step, about 3x
# faster on one request (25 -> 75-85 tokens/s). DETECTIVIA_VLLM_ARGS="" turns it off. The
# JSON must stay inside single quotes: the flags are split like a shell command line.
MTP_ARGS = (
    "--speculative-config '" + json.dumps({"method": "mtp", "num_speculative_tokens": 3}) + "'"
)
# The image carries them base64-encoded: Modal writes image variables into a Dockerfile ENV
# line, which cannot parse the quotes. The container reads them back from there.
if modal.is_local():
    EXTRA_VLLM_ARGS = os.environ.get("DETECTIVIA_VLLM_ARGS", MTP_ARGS)
else:
    EXTRA_VLLM_ARGS = base64.b64decode(os.environ.get("DETECTIVIA_VLLM_ARGS_B64", "")).decode()

# Only this file's own machine has the repository; in the container it is under /app.
ROOT = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/app")
HF_DIR = "/root/.cache/huggingface"
VLLM_CACHE_DIR = "/root/.cache/vllm"
DATA_DIR = "/data"
SEED_DIR = "/app/seed"
VLLM_PORT = 8001
VLLM_URL = f"http://127.0.0.1:{VLLM_PORT}"

# Sampling as the model card recommends for non-thinking mode. Thinking is off everywhere:
# for the case writer and checker it made a case take over half an hour, and the checker's
# answer was often cut off by its own thoughts (thinking_tokens is room added to max_tokens,
# not a cap on the thoughts), which loses the case. To try it again for one run:
#   casegen --profiles '{"case_checker": {"thinking": true, "temperature": 1.0,
#                        "top_p": 0.95, "thinking_tokens": 4096}}'
_NO_THINKING = {"thinking": False, "temperature": 0.7, "top_p": 0.8}
PROFILES = {
    "npc": _NO_THINKING,
    "classifier": {**_NO_THINKING, "temperature": 0.0},
    "judge": {**_NO_THINKING, "temperature": 0.0},
    "case_generator": {**_NO_THINKING, "timeout_s": 900},
    "case_checker": {**_NO_THINKING, "temperature": 0.0, "timeout_s": 900},
}
APP_ENV = {
    "DETECTIVIA_DATA_DIR": DATA_DIR,
    "DETECTIVIA_LLM__PROVIDER": "vllm",
    "DETECTIVIA_LLM__MODEL": MODEL_NAME,
    "DETECTIVIA_LLM__BASE_URL": f"{VLLM_URL}/v1",
    "DETECTIVIA_LLM__MAX_TOKENS": "1024",
    "DETECTIVIA_LLM__TIMEOUT_S": "300",
    "DETECTIVIA_LLM__THINKING": "false",
    "DETECTIVIA_LLM_PROFILES": json.dumps(PROFILES),
    # The page's address on Cloudflare Pages (comma-separated), read when you deploy.
    "DETECTIVIA_CORS_ORIGINS": os.environ.get("DETECTIVIA_CORS_ORIGINS", ""),
    # Read on your machine when you deploy; the container only sees the image's variables.
    "DETECTIVIA_VLLM_ARGS_B64": base64.b64encode(EXTRA_VLLM_ARGS.encode()).decode(),
    "HF_HOME": HF_DIR,
    # Kernels FlashInfer compiles are kept in the cache Volume, not redone every start.
    "FLASHINFER_WORKSPACE_BASE": f"{VLLM_CACHE_DIR}/flashinfer",
    "HF_XET_HIGH_PERFORMANCE": "1",
}

_IGNORE = ["**/__pycache__", "**/.venv", "**/*.egg-info", "**/.pytest_cache", "tests"]
_MANIFESTS = [
    "pyproject.toml",
    "uv.lock",
    "packages/core/pyproject.toml",
    "backend/pyproject.toml",
    "workers/pyproject.toml",
    "training/pyproject.toml",
]

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu24.04", add_python="3.12")
    .entrypoint([])
    .pip_install("uv==0.9.4")
    # vLLM in its own environment: its pins must not decide the app's.
    .run_commands(
        "uv venv /opt/vllm --python 3.12",
        f"uv pip install --python /opt/vllm/bin/python vllm=={VLLM_VERSION}",
    )
    # FlashInfer compiles some kernels on first use, with ninja.
    .run_commands("uv pip install --python /opt/vllm/bin/python ninja")
)
# The app's dependencies first, from the lock file, so a code change does not reinstall them.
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
    .env(APP_ENV)
    # The cases in the repository, copied into the data Volume when missing.
    .add_local_dir(ROOT / "data" / "cases", f"{SEED_DIR}/cases")
)

app = modal.App(APP_NAME, image=image)
hf_volume = modal.Volume.from_name("detectivia-hf", create_if_missing=True)
vllm_cache = modal.Volume.from_name("detectivia-vllm-cache", create_if_missing=True)
data_volume = modal.Volume.from_name("detectivia-data", create_if_missing=True)
VOLUMES = {HF_DIR: hf_volume, VLLM_CACHE_DIR: vllm_cache, DATA_DIR: data_volume}


# --- vLLM ---------------------------------------------------------------------------------


def _vllm_command(extra: str = EXTRA_VLLM_ARGS) -> list[str]:
    return [
        "/opt/vllm/bin/vllm",
        "serve",
        MODEL_REPO,
        "--served-model-name", MODEL_NAME,
        "--host", "127.0.0.1",
        "--port", str(VLLM_PORT),
        # Thoughts go to reasoning_content, not into the reply.
        "--reasoning-parser", "qwen3",
        # Text only: the vision tower is not loaded, which leaves more room for the KV cache.
        "--language-model-only",
        "--max-model-len", str(MAX_MODEL_LEN),
        "--kv-cache-dtype", "fp8",
        "--gpu-memory-utilization", "0.92",
        "--max-num-seqs", "16",
        # Every turn of a character repeats its persona: the shared prefix is computed once.
        "--enable-prefix-caching",
        *shlex.split(extra),
    ]  # fmt: skip


def _start_vllm(extra: str = EXTRA_VLLM_ARGS, timeout_s: float = 1200) -> subprocess.Popen[bytes]:
    env = {
        **os.environ,
        "HF_HUB_OFFLINE": "1",  # the weights come from the Volume
        # vLLM's own tools (ninja, for kernels it compiles on first use) are in its venv.
        "PATH": f"/opt/vllm/bin:{os.environ.get('PATH', '')}",
    }
    server = subprocess.Popen(_vllm_command(extra), env=env)
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"vLLM exited with code {server.returncode} while starting")
        try:
            urllib.request.urlopen(f"{VLLM_URL}/health", timeout=2)
            return server
        except OSError:
            time.sleep(2)
    server.kill()
    raise RuntimeError("vLLM did not start in time")


def _seed_cases() -> None:
    cases = Path(DATA_DIR) / "cases"
    cases.mkdir(parents=True, exist_ok=True)
    for seed in Path(SEED_DIR, "cases").glob("*.json"):
        if not (cases / seed.name).exists():
            shutil.copy2(seed, cases / seed.name)


@app.function(volumes={HF_DIR: hf_volume}, timeout=3600, cpu=4.0)
def download_model() -> None:
    """Fill the weights Volume once, without a GPU, so no GPU time is spent downloading."""
    subprocess.run(["/opt/vllm/bin/hf", "download", MODEL_REPO], check=True)
    hf_volume.commit()


# --- the game -----------------------------------------------------------------------------


@app.cls(
    gpu=GPU,
    volumes=VOLUMES,
    cpu=4.0,
    memory=32768,
    scaledown_window=300,
    max_containers=1,
    timeout=900,
    startup_timeout=1500,  # the first start compiles kernels for this GPU (cached after)
)
@modal.concurrent(max_inputs=32)
class Server:
    @modal.enter()
    def start(self) -> None:
        """Once per container: vLLM up with the model loaded, the data seeded."""
        self.vllm = _start_vllm()
        vllm_cache.commit()
        _seed_cases()

    @modal.exit()
    def stop(self) -> None:
        data_volume.commit()
        self.vllm.terminate()

    @modal.asgi_app()
    def web(self):  # type: ignore[no-untyped-def]
        # Imported here: DETECTIVIA_DATA_DIR is read when the module loads.
        from detectivia_backend.main import app as api

        return api


# --- case generation on the real model, from your machine ----------------------------------


@app.function(gpu=GPU, volumes=VOLUMES, cpu=4.0, memory=32768, timeout=6 * 3600)
def casegen(args: str = "bench -n 4", profiles: str = "", vllm_args: str | None = None) -> None:
    """Run ``detectivia-casegen <args>`` next to the model, e.g. ``bench``, ``eval-checker``
    or ``generate``. Output goes to the data Volume:
    ``uvx modal volume get detectivia-data casegen/bench`` brings it home.

    ``profiles`` (JSON) changes the deployed role settings for this run only, to measure
    them before deploying, e.g. ``--profiles '{"case_generator": {"thinking": false}}'``.
    ``vllm_args`` replaces the deployed extra ``vllm serve`` flags for this run."""
    merged = {
        role: {**settings, **json.loads(profiles or "{}").get(role, {})}
        for role, settings in PROFILES.items()
    }
    env = {**os.environ, "DETECTIVIA_LLM_PROFILES": json.dumps(merged)}
    server = _start_vllm(EXTRA_VLLM_ARGS if vllm_args is None else vllm_args)
    try:
        _seed_cases()
        subprocess.run(["detectivia-casegen", *args.split()], check=True, cwd=DATA_DIR, env=env)
    finally:
        data_volume.commit()
        server.terminate()
