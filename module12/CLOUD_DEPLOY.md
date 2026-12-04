# Cloud Deployment Guide — Render & Railway

Your repository (`acesudo/mini_project_gitrepo`) is pre-configured for one-click cloud deployment on **Render** (`render.yaml`) and **Railway** (`railway.toml`).

> **Memory Note:** PyTorch + FaceNet (`InceptionResnetV1`) + OpenCV consumes roughly **600–900 MB RAM** at runtime. Use a plan with at least **1 GB RAM** (Render `starter` or Railway Hobby/Trial) to prevent Out-Of-Memory (OOM) restarts.

---

## Option A: Deploy on Render (via `render.yaml` Blueprint)

1. Sign in to [Render](https://dashboard.render.com/) with your GitHub account.
2. Click **New +** $\to$ **Blueprint**.
3. Select your repository: **`acesudo/mini_project_gitrepo`** (branch `main`).
4. Render detects [`render.yaml`](../render.yaml) automatically, provisioning:
   - **`face-attendance`** web service built from [`Dockerfile`](../Dockerfile) with `/health` check.
   - **`face-attendance-db`** managed PostgreSQL database (connection URL automatically normalized by `module6/database.py`).
   - Auto-generated cryptographic values for `SECRET_KEY` and `BIOMETRIC_HMAC_KEY`.
5. Click **Apply**. Once live, open:
   - Dashboard & Kiosk: `https://<your-app>.onrender.com/dashboard/`
   - Swagger API Docs: `https://<your-app>.onrender.com/docs`

---

## Option B: Deploy on Railway (via `railway.toml`)

1. Sign in to [Railway](https://railway.app/) with your GitHub account.
2. Click **New Project** $\to$ **Deploy from GitHub repo** $\to$ select **`acesudo/mini_project_gitrepo`**.
3. Railway reads [`railway.toml`](../railway.toml) and builds [`Dockerfile`](../Dockerfile).
4. *(Recommended for persistent data)* Click **+ New** $\to$ **Database** $\to$ **Add PostgreSQL**, then in your backend service **Variables** tab add:
   - `DATABASE_URL=${{Postgres.DATABASE_URL}}`
   - `SECRET_KEY` (32+ random characters)
   - `BIOMETRIC_HMAC_KEY` (32+ random characters)
   - `AUTH_ENABLED=false` (set to `true` once admin auth enforcement is desired)
   - `FACE_MATCH_THRESHOLD=0.70`
5. Generate a public domain under **Settings** $\to$ **Networking** $\to$ **Generate Domain** and open `https://<your-domain>.up.railway.app/dashboard/`.

---

## WebRTC Camera Note
Both Render and Railway provide **HTTPS** URLs automatically, which is required by Chrome, Edge, and Safari to allow webcam access (`navigator.mediaDevices.getUserMedia`) on remote hosts.
