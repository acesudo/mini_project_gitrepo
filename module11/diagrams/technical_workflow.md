# Technical Workflow Diagram — Enrollment & Daily Attendance

Side-by-side workflow illustrating the **Enrollment Pipeline** (offline/onboarding) and the **Recognition & Attendance Pipeline** (real-time operation).

```mermaid
flowchart TD
    subgraph Enrollment["Phase 1: Student Enrollment Workflow (Modules 2, 3, 4, 6, 7)"]
        E1["Capture / Upload >= 3 Face Samples"] --> E2["Haar Cascade Face Detection"]
        E2 --> E3{"Single Face & Quality OK?\n(Brightness 40-220, Blur Var >= 50)"}
        E3 -- "No" --> E4["Reject Sample with Reason"]
        E3 -- "Yes" --> E5["Resize & Standardize 160x160 RGB"]
        E5 --> E6["FaceNet Inference (512-d Vector per Sample)"]
        E6 --> E7["Compute Mean & L2 Re-Normalize"]
        E7 --> E8["Persist 2048-byte BLOB in students Table"]
        E8 --> E9["Discard Raw Face Images & Reload Gallery"]
    end

    subgraph Recognition["Phase 2: Daily Live Attendance Workflow (Modules 5, 6, 7, 8)"]
        R1["WebRTC Kiosk Captures Frame"] --> R2["POST /recognition/frame"]
        R2 --> R3["Haar Cascade Detects All Faces"]
        R3 --> R4["FaceNet Generates Query Embedding q"]
        R4 --> R5["Matrix Dot Product: scores = E . q"]
        R5 --> R6{"Best Cosine Score >= 0.70?"}
        R6 -- "No" --> R7["Classify as UNKNOWN (No DB Write)"]
        R6 -- "Yes" --> R8{"Marked Present Today?"}
        R8 -- "Yes" --> R9["Suppress Duplicate (already_marked=True)"]
        R8 -- "No" --> R10["Insert Attendance Row + Confidence"]
        R10 --> R11["Refresh Dashboard KPIs & Daily Table"]
    end
```
