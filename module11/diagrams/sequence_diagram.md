# Sequence Diagram — Live Attendance Recognition Flow

Chronological interaction trace across frontend, API gateway, vision pipeline, matching engine, and relational storage during a live classroom scan.

```mermaid
sequenceDiagram
    autonumber
    actor S as Student
    participant UI as "Module 8 Kiosk (WebRTC)"
    participant API as "Module 7 FastAPI (/recognition/frame)"
    participant CV as "Modules 2 & 3 (Haar + Preproc)"
    participant FN as "Module 4 (FaceNet InceptionResnetV1)"
    participant FM as "Module 5 (FaceMatcher Gallery)"
    participant DB as "Module 6 (AttendanceManager + SQLite/PostgreSQL)"

    S->>UI: Stands before classroom webcam
    UI->>UI: Captures video frame (JPEG Blob)
    UI->>API: POST /recognition/frame (multipart image, mark_attendance=true)
    API->>CV: detect_faces(frame)
    CV-->>API: List of bounding boxes [(x, y, w, h)]

    alt No faces detected
        API-->>UI: 200 OK {faces_detected: 0, results: []}
    else One or more faces detected
        loop For each detected face bbox
            API->>CV: preprocess_face(frame, bbox) -> 160x160 RGB
            API->>FN: generate_embedding(face_rgb)
            FN-->>API: 512-d L2-normalized float32 vector
            API->>FM: match_embedding(query_embedding)
            FM->>FM: Vectorized cosine similarity (E . q)
            alt Similarity >= 0.70 threshold
                FM-->>API: MatchResult(student_id, confidence, is_known=True)
                API->>DB: mark_attendance(student_id, confidence)
                DB->>DB: Check UniqueConstraint(student_id, date)
                alt First scan today
                    DB-->>API: Success (marked=True, new record)
                else Already marked today
                    DB-->>API: Duplicate blocked (marked=False, already_marked=True)
                end
            else Similarity < 0.70 threshold
                FM-->>API: MatchResult(student_id="UNKNOWN", is_known=False)
                Note right of API: Unknown faces are never marked present
            end
        end
        API-->>UI: 200 OK FrameRecognitionOut (results + attendance status)
        UI-->>S: Renders green/red bounding box overlay & chimes on mark
    end
```
