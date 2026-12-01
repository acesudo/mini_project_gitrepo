# Use Case Diagram — Face Attendance System

This diagram illustrates the primary system actors (`Student`, `Attendance Kiosk`, `Teacher`, `System Administrator`) and their interactions with the Face Attendance platform.

```mermaid
flowchart LR
    %% Actors
    Student(["Student"])
    Kiosk(["Attendance Kiosk"])
    Teacher(["Teacher"])
    Admin(["System Administrator"])

    subgraph System["Face Attendance System Boundary"]
        direction TB
        UC1["UC1: Live Face Scan & Recognition"]
        UC2["UC2: Mark Daily Attendance"]
        UC3["UC3: Duplicate Attendance Suppression"]
        UC4["UC4: Register Student & Facial Samples"]
        UC5["UC5: Update / Delete Student Profile"]
        UC6["UC6: View Today's Attendance Log"]
        UC7["UC7: Manual Attendance Override"]
        UC8["UC8: View Monthly Analytics & Defaulters"]
        UC9["UC9: Export CSV Attendance Reports"]
        UC10["UC10: Authenticate User & Issue JWT"]
        UC11["UC11: Manage System Accounts & Roles"]
    end

    %% Actor associations
    Student --> UC1
    Kiosk --> UC1
    UC1 --> UC2
    UC2 -.->|"includes"| UC3

    Admin --> UC10
    Admin --> UC11
    Admin --> UC4
    Admin --> UC5
    Admin --> UC6
    Admin --> UC7
    Admin --> UC8
    Admin --> UC9

    Teacher --> UC10
    Teacher --> UC6
    Teacher --> UC7
    Teacher --> UC8
    Teacher --> UC9
```

## Actor Responsibilities

| Actor | Role Description |
|---|---|
| **Student** | Presents face at the classroom WebRTC kiosk for automated daily attendance. |
| **Attendance Kiosk** | Captures live webcam frames and submits them to `/recognition/frame` for identification. |
| **Teacher** | Reviews today's attendance, inspects student history, marks manual overrides, monitors `< 75%` defaulters, and exports CSV reports. |
| **System Administrator** | Manages user accounts (`admin`, `teacher`, `kiosk`), enrolls new students with multi-sample face images, and executes data erasure (`DELETE /students/{id}`). |
