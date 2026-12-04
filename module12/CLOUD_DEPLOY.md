# Free Cloud Deployment Guide — Hugging Face Spaces & Render

Your repository (`acesudo/mini_project_gitrepo`) is configured for **$0 / free** public HTTPS deployment.

---

## Best Free Option: Hugging Face Spaces (16 GB RAM Free, No Credit Card)

PyTorch + FaceNet (`InceptionResnetV1`) + OpenCV needs ~600–900 MB RAM at runtime. **Hugging Face Spaces** gives **2 vCPU and 16 GB RAM completely free** with an automatic **HTTPS** URL (required by browsers for webcam access).

### Deploy in 4 Steps:
1. Create a free account on **https://huggingface.co/join** (no credit card needed).
2. Go to **https://huggingface.co/new-space**:
   - **Space name**: `face-attendance`
   - **Select the Space SDK**: **Docker** $\to$ **Blank**
   - **Hardware**: **CPU basic · 2 vCPU · 16 GB · FREE**
   - Click **Create Space**.
3. Create an Access Token (Write) at **https://huggingface.co/settings/tokens**, then push your repo to your new Space from your project terminal:
   ```powershell
   git remote add hf https://huggingface.co/spaces/<YOUR_HF_USERNAME>/face-attendance
   git push hf main
   ```
   *(If Hugging Face asks for a password, paste your Access Token.)*
4. In your Space's `README.md` metadata header on Hugging Face, ensure:
   ```yaml
   app_port: 8000
   ```
   Once the Docker build finishes, open **`https://<YOUR_HF_USERNAME>-face-attendance.hf.space/dashboard/`**!

---

## Alternative Free Option: Render Free Blueprint (`render.yaml`)

`render.yaml` is set to **`plan: free`** (`$0/month`).
1. Sign in to **https://dashboard.render.com/** with GitHub.
2. Click **New +** $\to$ **Blueprint** $\to$ select **`acesudo/mini_project_gitrepo`** (`main`).
3. Click **Apply**.

> **Important Note on Render Free Tier:** Render's free tier provides **512 MB RAM** and spins down after 15 minutes of inactivity. If FaceNet model loading exceeds 512 MB RAM on Render Free, use **Hugging Face Spaces** above (16 GB RAM free).
