# infra

- `docker/python.Dockerfile` — single recipe for every Python service; pick the workspace
  member with `--build-arg PACKAGE=detectivia-backend|detectivia-workers|detectivia-training`.
- `docker/frontend.Dockerfile` — Vite dev server.
- `../docker-compose.yml` — local stack: backend, worker, frontend, Redis, Postgres, and
  (with `--profile gpu`) a vLLM OpenAI-compatible server for self-hosted models.

Deployment manifests (Kubernetes/Terraform) will live here once there is something to deploy.
