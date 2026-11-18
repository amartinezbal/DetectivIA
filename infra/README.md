# infra

- `docker/python.Dockerfile` — single recipe for every Python service; pick the workspace
  member with `--build-arg PACKAGE=detectivia-backend|detectivia-workers|detectivia-training`.
- `docker/frontend.Dockerfile` — Vite dev server.
- `../docker-compose.yml` — local stack: backend, worker, frontend, Redis, Postgres, and
  (with `--profile gpu`) a vLLM OpenAI-compatible server for self-hosted models.

- `modal/deploy.py` — the game API and vLLM (Qwen3.8-27B FP8) on one Modal L40S, for friends to play (below).

## Hosting on Modal + Cloudflare Pages

```bash
uvx modal setup                                     # or: modal token set ... (once)
uvx modal run infra/modal/deploy.py::download_model # once: weights (~30 GB) into a Volume, no GPU
DETECTIVIA_CORS_ORIGINS=https://<project>.pages.dev uvx modal deploy infra/modal/deploy.py
curl https://<workspace>--detectivia-server-web.modal.run/health   # wakes it (cold start: minutes)
uvx modal run infra/modal/deploy.py::casegen --args "bench -n 4"  # casegen on the real model
```

Page, on Cloudflare Pages (Git integration): root directory `frontend`, build command
`pnpm build`, output directory `dist`, variable `VITE_API_URL` =
`https://<workspace>--detectivia-server-web.modal.run`. Or build locally and upload:
`cd frontend && VITE_API_URL=... pnpm build && npx wrangler pages deploy dist --project-name <project>`.
The page's address must be in `DETECTIVIA_CORS_ORIGINS` when you deploy the API
(comma-separate several, e.g. a custom domain). Rebuild the page when the API URL changes.
