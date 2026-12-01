# Data Flow Diagrams (DFD Level-0 & Level-1)

## Level-0 DFD (Context Diagram)

```mermaid
flowchart LR
    Student(["Student"])
    Teacher(["Teacher / Admin"])
    Kiosk(["Webcam / Kiosk Terminal"])

    System(("0.0\nFace Attendance\nManagement System"))
    DB[("Attendance & Biometric\nDatabase")]

    Kiosk -->|"Live Video Frames"| System
    Student -->|"Enrollment Photos & Profile"| System
    Teacher -->|"Login, Search, Filters, Override"| System

    System -->|"Live Recognition Overlay & Status"| Kiosk
    System -->|"Daily Logs, Monthly %, CSV Reports"| Teacher
    System <-->|"Student Profiles, 512-d Embeddings, Attendance"| DB
```

---

## Level-1 DFD (Detailed Sub-Processes)

```mermaid
flowchart TD
    %% External Entities
    Cam(["Webcam / Kiosk"])
    Admin(["Teacher / Admin"])

    %% Processes
    P1(("1.0\nFrame Acquisition\n& Face Detection"))
    P2(("2.0\nFace Quality &\nPreprocessing"))
    P3(("3.0\nFaceNet Embedding\nGeneration"))
    P4(("4.0\nVector Similarity\nMatching"))
    P5(("5.0\nAttendance Validation\n& Deduplication"))
    P6(("6.0\nAuth, Analytics &\nCSV Reporting"))

    %% Data Stores
    D1[("D1: students\n(Profiles & 512-d BLOB)")]
    D2[("D2: attendance\n(Daily Logs & Confidence)")]
    D3[("D3: users\n(Credentials & Roles)")]

    %% Flows
    Cam -->|"Raw BGR Frame"| P1
    P1 -->|"Face Crops (x,y,w,h)"| P2
    P2 -->|"160x160 Standardized RGB"| P3
    P3 -->|"512-d Unit Vector"| P4
    D1 -->|"Gallery Embeddings Matrix"| P4
    P4 -->|"Matched Student ID + Score"| P5
    P5 -->|"Verified Daily Record"| D2

    Admin -->|"JWT Credentials"| P6
    D3 -->|"User & Role Verification"| P6
    Admin -->|"Student Enrollment Samples"| P2
    P3 -->|"Averaged Enrollment Vector"| D1
    D2 -->|"Daily/Monthly Aggregations"| P6
    D1 -->|"Enrolled Roster"| P6
    P6 -->|"Dashboard Views & CSV Export"| Admin
```
