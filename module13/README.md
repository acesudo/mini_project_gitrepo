# Module 13 — CI/CD & Protected Main Branch Governance

Automates testing, pull-request validation, and Docker container verification on GitHub using **GitHub Actions**, completing the Face Attendance engineering lifecycle.

---

## 1. CI/CD Pipeline Overview (`.github/workflows/ci.yml`)

Every push or pull request targeting `main` triggers a two-stage pipeline:

```
Push / Pull Request to main
          |
          v
+---------------------------------------+
| Job 1: test (Matrix: Python 3.11/3.12)|
| - Checkout & setup Python + pip cache |
| - Install OpenCV libs (libgl1/glib)   |
| - Cache FaceNet vggface2 weights      |
| - Install deps + facenet --no-deps    |
| - Execute: pytest tests/ -v           |
+---------------------------------------+
          |
          v (only if all tests pass)
+---------------------------------------+
| Job 2: docker-check                   |
| - Validate docker-compose.yml syntax  |
| - Build production Dockerfile image   |
+---------------------------------------+
```

### Pull Request Template
`.github/pull_request_template.md` automatically pre-fills a standardized review checklist on every newly opened pull request in GitHub.

---

## 2. Setting Up a Protected `main` Branch on GitHub

To enforce Module 13 governance in your GitHub repository (`acesudo/mini_project_gitrepo`):

1. Open your repository on GitHub and navigate to **Settings** $\to$ **Branches**.
2. Click **Add branch protection rule** (or **Add classic branch protection rule**).
3. Enter **Branch name pattern**: `main`.
4. Enable the following rules:
   - **Require a pull request before merging** (set required approvals to at least `1` when collaborating).
   - **Require status checks to pass before merging**:
     - Enable **Require branches to be up to date before merging**.
     - Select required checks:
       - `Automated Tests (Python 3.11)`
       - `Automated Tests (Python 3.12)`
       - `Docker & Compose Build Check`
   - **Do not allow bypassing the above settings** (recommended for team enforcement).
   - Keep **Allow force pushes** and **Allow deletions** unchecked.
5. Click **Create** / **Save changes**.

---

## 3. Verifying CI Locally

Run the same automated checks executed in GitHub Actions:

```powershell
# Run full test suite (Modules 4-13)
pytest tests/ -v

# Optional (if Docker Desktop is installed): validate Compose & image build
docker compose config -q
docker build -t face-attendance:ci .
```
