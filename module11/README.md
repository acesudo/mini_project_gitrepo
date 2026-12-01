# Module 11 — Technical Documentation & Project Architecture

Comprehensive technical and academic documentation for the **Face Attendance — AI-Powered Face Recognition Attendance Management System**. This module consolidates system design models, relational schemas, data flow diagrams, and college viva defense material.

---

## 1. Executive Summary

Manual classroom roll calls waste instructional time and remain susceptible to proxy attendance. **Face Attendance** automates daily classroom attendance using real-time computer vision and deep metric learning:

1. **Detection & Quality Assurance (Modules 1–3)**: OpenCV Haar Cascade classifiers localize facial regions, followed by Laplacian blur filtering (`var >= 50`) and illumination checks (`brightness` in `[40, 220]`).
2. **Deep Feature Extraction (Module 4)**: Pretrained **FaceNet (`InceptionResnetV1` on `vggface2`)** transforms aligned `160x160` RGB facial crops into compact, $L_2$-normalized **512-dimensional embeddings**.
3. **Vectorized Identity Matching (Module 5)**: Computes exact cosine similarity ($E \cdot q$) across the enrolled gallery with a calibrated acceptance threshold ($\tau = 0.70$), cleanly rejecting unregistered subjects as `UNKNOWN`.
4. **Transactional Persistence (Module 6)**: SQLAlchemy ORM targeting SQLite (local/dev) and PostgreSQL (production), enforcing single-entry daily attendance via `UniqueConstraint("student_id", "date")`.
5. **REST API & Teacher Dashboard (Modules 7–8)**: FastAPI service mounting a responsive WebRTC kiosk and analytics SPA at `/dashboard/`.
6. **Security & Privacy (Modules 9–10)**: `bcrypt` password hashing, `HS256` JWT RBAC (`admin`, `teacher`, `kiosk`), HMAC-SHA256 biometric embedding integrity checks, zero raw-image retention, and 92 automated tests.

---

## 2. Architecture & UML Diagrams Index

All diagrams are authored in GitHub Flavored Markdown using standard Mermaid syntax and render natively on GitHub, GitLab, VS Code, and Markdown previewers:

| Diagram | File | Purpose |
|---|---|---|
| **Use Case Diagram** | [`diagrams/use_case.md`](diagrams/use_case.md) | Actors (`Student`, `Attendance Kiosk`, `Teacher`, `System Administrator`) and system capabilities |
| **Sequence Diagram** | [`diagrams/sequence_diagram.md`](diagrams/sequence_diagram.md) | End-to-end chronological interaction trace during live attendance marking |
| **Data Flow Diagrams** | [`diagrams/dfd_level_0_and_1.md`](diagrams/dfd_level_0_and_1.md) | Level-0 Context Diagram and Level-1 Sub-Process & Data Store breakdown |
| **ER Diagram** | [`diagrams/er_diagram.md`](diagrams/er_diagram.md) | Relational schema for `students`, `attendance`, and `users` tables |
| **State Transition Diagram** | [`diagrams/state_transition.md`](diagrams/state_transition.md) | Transaction lifecycle states from idle camera feed to persisted attendance |
| **Technical Workflow Diagram** | [`diagrams/technical_workflow.md`](diagrams/technical_workflow.md) | Side-by-side Enrollment vs. Daily Recognition pipelines |
| **System Architecture Diagram** | [`diagrams/system_architecture.md`](diagrams/system_architecture.md) | 4-tier architecture (Client UI, FastAPI/Auth, AI Core, Relational DB) |

---

## 3. Module-by-Module System Map

| Module | Directory | Core Responsibility |
|---|---|---|
| **Module 1** | `module1/` | Webcam frame capture & preprocessing fundamentals |
| **Module 2** | `module2/` | Haar Cascade face, eye, and smile detection (`detect_faces`) |
| **Module 3** | `module3/` | Student registration rules, face preprocessing (`160x160`), and quality validation |
| **Module 4** | `module4/` | `FaceEmbeddingGenerator` — 512-d $L_2$-normalized FaceNet vectors & sample averaging |
| **Module 5** | `module5/` | `FaceMatcher` — vectorized cosine similarity, Euclidean distance, and gallery matching |
| **Module 6** | `module6/` | SQLAlchemy models (`Student`, `Attendance`), `AttendanceManager`, duplicate prevention |
| **Module 7** | `module7/` | FastAPI REST API (`/students`, `/recognition`, `/attendance`, `/health`) |
| **Module 8** | `module8/` | Teacher/Admin HTML/CSS/JS SPA dashboard & WebRTC attendance kiosk |
| **Module 9** | `module9/` | JWT auth (`PyJWT`), `bcrypt`, RBAC (`User`), `BiometricSigner` HMAC, security headers |
| **Module 10** | `module10/` | Synthetic face test generator, FAR/FRR benchmarker, detection/robustness/E2E tests |
| **Module 11** | `module11/` | Architectural diagrams, academic report documentation, and [`VIVA_QA.md`](VIVA_QA.md) |

---

## 4. Technology Stack Summary

| Layer | Technologies Used |
|---|---|
| **Frontend / Kiosk** | HTML5, CSS3, Vanilla ES6+ JavaScript, WebRTC (`getUserMedia`), HTML5 Canvas |
| **Backend & Security** | Python 3.14, FastAPI, Uvicorn, Pydantic v2, PyJWT (`HS256`), bcrypt, HMAC-SHA256 |
| **Computer Vision & AI** | OpenCV (`cv2` Haar Cascades, Laplacian variance), PyTorch, `facenet-pytorch` (`InceptionResnetV1`) |
| **Database & ORM** | SQLAlchemy 2.x, SQLite (development), PostgreSQL (production target) |
| **Testing & QA** | `pytest`, FastAPI `TestClient` (`httpx`), procedural synthetic face test bench |
