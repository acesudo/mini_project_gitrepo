# State Transition Diagram — Attendance Transaction Lifecycle

Models the operational states of a single frame recognition and attendance recording transaction.

```mermaid
stateDiagram-v2
    [*] --> Idle: Kiosk Streaming Active
    Idle --> FrameCaptured: Timer Trigger (Auto-Scan 2s / Manual)
    FrameCaptured --> DetectingFaces: Run Haar Cascade

    DetectingFaces --> Idle: Zero Faces Found
    DetectingFaces --> Preprocessing: Face Bounding Box Found

    Preprocessing --> QualityRejected: Blur (Var < 50) or Lighting Out-of-Bounds
    QualityRejected --> Idle: Skip Sample

    Preprocessing --> ExtractingEmbedding: 160x160 RGB Standardized
    ExtractingEmbedding --> MatchingGallery: 512-d L2-Normalized Vector

    MatchingGallery --> UnknownRejected: Max Cosine Sim < 0.70
    UnknownRejected --> Idle: Render Red Box ("UNKNOWN")

    MatchingGallery --> CheckingDuplicate: Max Cosine Sim >= 0.70
    CheckingDuplicate --> AlreadyMarked: Record Exists for (student_id, today)
    AlreadyMarked --> Idle: Render Amber/Blue Box ("Already Present")

    CheckingDuplicate --> AttendanceRecorded: Insert Row in Attendance Table
    AttendanceRecorded --> Idle: Render Green Box + Audio Chime + Update KPI
```
