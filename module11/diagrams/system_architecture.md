# System Architecture Diagram — 4-Tier Design

High-level layered architecture showing how all modules (Modules 1–10) collaborate across presentation, API/security, AI inference, and persistence tiers.

```mermaid
flowchart TB
    subgraph ClientTier["1. Client & Presentation Tier (Module 8)"]
        WebUI["Teacher / Admin SPA Dashboard\n(HTML5, CSS3, Vanilla JS)"]
        KioskUI["Live WebRTC Kiosk\n(Webcam Stream + Canvas Overlay)"]
    end

    subgraph APITier["2. API Gateway & Security Tier (Modules 7 & 9)"]
        FastAPI["FastAPI Application Factory\n(CORS + SecurityHeadersMiddleware)"]
        Auth["Auth & RBAC Router\n(JWT HS256, bcrypt, admin/teacher/kiosk)"]
        Routes["REST Routers\n(/students, /recognition, /attendance, /health)"]
    end

    subgraph AITier["3. Computer Vision & Deep Learning Core (Modules 1-5)"]
        OpenCV["OpenCV + Haar Cascades\n(Frame Prep, Face Detection, Quality Gates)"]
        FaceNet["FaceNet InceptionResnetV1\n(VGGFace2 Weights -> 512-d L2 Vectors)"]
        Matcher["FaceMatcher Engine\n(Vectorized Cosine Similarity, Threshold 0.70)"]
        Crypto["BiometricSigner\n(HMAC-SHA256 Embedding Integrity)"]
    end

    subgraph DataTier["4. Persistence & Testing Tier (Modules 6 & 10)"]
        ORM["AttendanceManager & UserManager\n(SQLAlchemy ORM Sessions)"]
        DB[("SQLite (Dev) / PostgreSQL (Prod)\nstudents | attendance | users")]
    end

    WebUI <-->|"HTTPS / JSON + CSV Export"| FastAPI
    KioskUI -->|"Multipart Frame Upload"| FastAPI
    FastAPI --> Auth
    FastAPI --> Routes
    Routes --> OpenCV
    OpenCV --> FaceNet
    FaceNet --> Matcher
    FaceNet --> Crypto
    Routes --> ORM
    Matcher --> ORM
    ORM <-->|"ACID Transactions & UniqueConstraint"| DB
```
