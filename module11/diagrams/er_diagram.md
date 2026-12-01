# Entity-Relationship (ER) Diagram

Relational database schema implemented in `module6/models.py` and `module9/models.py` using SQLAlchemy ORM (portable across SQLite and PostgreSQL).

```mermaid
erDiagram
    STUDENTS {
        string student_id PK "VARCHAR(30), uppercase identifier"
        string name "VARCHAR(100), NOT NULL"
        string department "VARCHAR(100), NOT NULL"
        int semester "INTEGER, NOT NULL (1-12)"
        blob face_embedding "BYTEA/BLOB, nullable, 2048 bytes (512 x float32)"
        datetime created_at "TIMESTAMP, default NOW()"
    }

    ATTENDANCE {
        int attendance_id PK "INTEGER, autoincrement"
        string student_id FK "VARCHAR(30), ON DELETE CASCADE"
        date date "DATE, NOT NULL, indexed"
        time time "TIME, NOT NULL"
        string status "VARCHAR(20), Present or Late"
        float confidence "FLOAT, nullable (0.0 to 1.0)"
        datetime created_at "TIMESTAMP, default NOW()"
    }

    USERS {
        int id PK "INTEGER, autoincrement"
        string username UK "VARCHAR(50), unique, indexed"
        string hashed_password "VARCHAR(255), bcrypt hash"
        string role "VARCHAR(20), admin / teacher / kiosk"
        string full_name "VARCHAR(100), nullable"
        boolean is_active "BOOLEAN, default TRUE"
        datetime created_at "TIMESTAMP, UTC timestamp"
    }

    STUDENTS ||--o{ ATTENDANCE : "has_records (uq_student_daily_attendance)"
```

## Key Integrity Constraints
1. **Primary Key**: `students.student_id` uniquely identifies each enrolled student; `attendance.attendance_id` and `users.id` auto-increment.
2. **Foreign Key & Cascade Deletion**: `attendance.student_id` references `students.student_id` with `ON DELETE CASCADE`, ensuring full erasure of attendance history when a student is removed ("Right to Be Forgotten").
3. **Duplicate Prevention Constraint**: `UniqueConstraint("student_id", "date", name="uq_student_daily_attendance")` prevents multiple attendance entries for the same student on the same calendar date at the database engine level.
4. **Compact Biometric Storage**: `face_embedding` stores raw IEEE-754 `float32` bytes ($512 \times 4 = 2048\text{ bytes}$ per student).
