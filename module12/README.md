# Module 12 — Docker & PostgreSQL Deployment Guide

Production containerization for **Face Attendance**, packaging the FastAPI backend, Module 8 Teacher/Admin Dashboard, FaceNet vision pipeline, and PostgreSQL 16 into a reproducible multi-container stack.

---

## 1. Container Architecture

```
+-------------------------------------------------------------------+
|                        Docker Compose Stack                       |
|                                                                   |
|  +-----------------------------+      +------------------------+  |
|  |   backend (FastAPI + UI)    |      |   db (PostgreSQL 16)   |  |
|  |   Port: 8000                | ---> |   Port: 5432           |  |
|  |   Health: GET /health       | TCP  |   Health: pg_isready   |  |
|  +-----------------------------+      +------------------------+  |
|                |                                   |              |
|                v                                   v              |
|      [volume: torch_cache]              [volume: postgres_data]   |
+-------------------------------------------------------------------+
```

### Included Files
- **`Dockerfile`**: Python 3.11-slim image with OpenCV dependencies (`libgl1`, `libglib2.0-0`), `psycopg2-binary`, `facenet-pytorch` (`--no-deps` to preserve NumPy 2.x), non-root `appuser`, and container health check.
- **`.dockerignore`**: Excludes `.venv/`, `.git/`, `.env`, `data/`, `*.db`, and `tests/` from the production build context.
- **`docker-compose.yml`**: Orchestrates `db` (`postgres:16-alpine`) and `backend`, waiting for database health before starting Uvicorn.
- **`module12/entrypoint.sh`**: Initializes SQLAlchemy tables before launching `uvicorn module7.app:create_app --factory`.

---

## 2. Quick Start (Docker Compose)

### Step 1: Configure Production Environment Variables
Copy `.env.example` to `.env` and replace all placeholder secrets:
```bash
cp .env.example .env
```
Update at minimum:
- `POSTGRES_PASSWORD`: Strong database password
- `SECRET_KEY`: Random 32+ byte secret (`openssl rand -hex 32`)
- `BIOMETRIC_HMAC_KEY`: Random secret key for biometric embedding integrity
- `INITIAL_ADMIN_PASSWORD`: Change from default before first boot
- `AUTH_ENABLED=true`: Enforces JWT Bearer authentication on protected routes

### Step 2: Build and Launch the Stack
```bash
docker compose up --build -d
```

### Step 3: Verify Health & Access UI
- **Check container status**:
  ```bash
  docker compose ps
  docker compose logs -f backend
  ```
- **API Health**: `http://localhost:8000/health`
- **Teacher/Admin Dashboard & Kiosk**: `http://localhost:8000/dashboard/`
- **Interactive OpenAPI Docs**: `http://localhost:8000/docs`

---

## 3. Useful Operations Commands

| Action | Command |
|---|---|
| Stop stack (preserve DB volume) | `docker compose down` |
| Stop & wipe all volumes (reset DB) | `docker compose down -v` |
| Rebuild backend only | `docker compose up --build -d backend` |
| Backup PostgreSQL database | `docker compose exec db pg_dump -U faceadmin attendance_db > backup.sql` |
| Restore PostgreSQL database | `cat backup.sql \| docker compose exec -T db psql -U faceadmin attendance_db` |
| Run standalone backend image (SQLite) | `docker build -t face-attendance . && docker run -p 8000:8000 face-attendance` |

---

## 4. Production Notes & Troubleshooting

1. **First-Run FaceNet Weight Download**: On initial container start, `facenet-pytorch` caches `vggface2` weights (~112 MB) into `/home/appuser/.cache/torch`, which is mounted as the named volume `torch_cache` so subsequent container restarts remain instant and offline-capable.
2. **Single vs. Multi-Worker Caution**: `UVICORN_WORKERS` defaults to `1` because `AppState` holds an in-memory `FaceMatcher` gallery synchronized via `threading.Lock`. Keep `--workers 1` unless backed by an external shared gallery cache.
3. **Webcam Access in Browsers (`getUserMedia`)**: Modern browsers allow WebRTC camera access on `http://localhost:8000` and `https://` origins. For LAN IP access across classrooms, terminate TLS using Nginx or Caddy in front of port `8000`.
