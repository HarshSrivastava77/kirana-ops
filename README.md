# KiranaOps

The API container listens on `PORT` (default `8010`) and runs as a non-root user.
Startup gives Postgres up to 30 seconds to wake, sets up checkpoints once, and
creates `UPLOAD_DIR`. `/health` reports process availability; `/ready` checks
startup, the compiled graph, and database connectivity.

For Railway, use a Neon direct connection URL with `sslmode=require`, not the
pooled URL. `railway.toml` selects the Dockerfile, `/ready`, a 120-second healthcheck
timeout, and up to three restarts on failure. Railway's [current documentation](https://docs.railway.com/config-as-code/reference)
marks this config format as legacy; confirm the same settings in its dashboard
before deploying a new service.

Set `APP_ENV=production`, `GROQ_API_KEY`, `DATABASE_URL`, `KIRANA_API_KEY`,
`SESSION_SECRET`, `LLM_MODEL`, `ROUTER_MODEL`, and `CORS_ORIGINS` in Railway.
`CORS_ORIGINS` must contain exact HTTPS frontend origins, without trailing slashes.
Use separate long random values for the API key and session secret. Browser code
receives only `VITE_API_URL`; the API key is for scripts.

Set `SESSION_TTL_MINUTES=60`, `SESSION_RATE_LIMIT=10/hour`, `RATE_LIMIT=20/hour`,
`REQUEST_TIMEOUT_SECONDS=120`, `MAX_STEPS=12`, and `UPLOAD_DIR=/app/data/uploads`.
Set `NYAYA_API_URL` to the deployed legal service URL, or leave it empty.
`NYAYA_API_KEY` and the three `LANGFUSE_*` variables are optional. Configured
tracing flushes at shutdown and excludes invoice and message contents.

Railway's container disk is temporary. Mount a Railway Volume at
`/app/data/uploads` if uploaded PDFs need to survive redeploys. Seed the demo
database once from your laptop; application startup does not reset the ledger.

To check production variables locally without displaying their values:

```powershell
$env:UV_PROJECT_ENVIRONMENT = ".venv-local"
uv run python scripts/check_env.py
```

Local Compose defines Postgres, the API on `http://localhost:8010`, and the web UI
on `http://localhost:8080`. Copy `.env.example` to `.env`, set the API and session
secrets, and keep `http://localhost:8080` in `CORS_ORIGINS`. Compose uses its local
Postgres connection and named volumes for database data and uploaded PDFs. Its
frontend image embeds `VITE_API_URL` at build time; Vercel builds the frontend
directly from `frontend/` in production.
