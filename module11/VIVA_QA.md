# College Viva Defense — Questions & Answers Guide (`VIVA_QA.md`)

Targeted technical explanations to help defend architectural, algorithmic, database, and security design choices during project evaluations and viva examinations.

---

### Q1. Why did you use FaceNet (`InceptionResnetV1`) instead of training a CNN classifier from scratch?
**Answer:**  
A standard CNN trained as a closed-set classifier (e.g., softmax over $N$ classes) requires retraining the entire neural network whenever a new student joins or leaves the college.  
**FaceNet** uses **deep metric learning** (Triplet Loss on `vggface2`) to project any human face into a 512-dimensional Euclidean hypersphere where distances directly represent facial similarity. Enrolling a new student requires only computing a forward-pass embedding (average of 3–5 quality-checked samples) and inserting a 2,048-byte vector into the database — enabling **zero-retraining one-shot/few-shot enrollment**.

---

### Q2. Why do you $L_2$-normalize embeddings and use Cosine Similarity instead of raw Euclidean Distance?
**Answer:**  
In `module4/face_embedding.py`, every 512-d embedding $v$ is divided by its $L_2$ norm so that $\|v\|_2 = 1.0$.  
For unit-normalized vectors:
$$\text{CosineSimilarity}(u, v) = \frac{u \cdot v}{\|u\|_2 \|v\|_2} = u \cdot v$$
And squared Euclidean distance relates algebraically as:
$$\|u - v\|_2^2 = 2 - 2(u \cdot v)$$
Thus, matching against $M$ registered students reduces to a single vectorized matrix-vector dot product $E \cdot q$ in `module5/face_matcher.py`, which runs in microseconds and yields an intuitive bounded confidence score in $[-1, 1]$ compared against our calibrated acceptance threshold $\tau = 0.70$.

---

### Q3. How do you prevent blurry, dark, or overexposed frames from corrupting student profiles?
**Answer:**  
Before an enrollment sample is passed to FaceNet, `module3/face_quality.py` enforces a three-stage quality gate (`validate_face_image`):
1. **Geometry check**: Ensures an exact `160x160x3` RGB crop.
2. **Brightness check**: Computes grayscale mean pixel intensity and rejects frames that are too dark ($< 40$) or overexposed ($> 220$).
3. **Blur check**: Computes the **variance of the Laplacian** (`cv2.Laplacian(gray, cv2.CV_64F).var()`) and rejects out-of-focus/motion-blurred frames with variance $< 50$.

During enrollment (`POST /students/register-with-faces`), at least 3 usable samples are required, and any rejected sample is returned in `rejected_samples` with its exact reason.

---

### Q4. How does the system guarantee a student cannot be marked present twice on the same day?
**Answer:**  
Duplicate attendance prevention is enforced at **two layers** in `module6/`:
1. **Application layer** (`AttendanceManager.mark_attendance`): Queries for an existing row matching `(student_id, date)` before inserting. If already present, the live recognition endpoint returns `already_marked=True` without failing, while manual entry returns HTTP `409 Conflict`.
2. **Database engine layer** (`module6/models.py`): Defines a composite database constraint:
   `UniqueConstraint("student_id", "date", name="uq_student_daily_attendance")`
   Even under concurrent rush-hour requests (verified in `tests/test_module10_e2e.py::test_concurrent_attendance_stress`), the database strictly permits at most one attendance record per student per date.

---

### Q5. How does the system handle unknown visitors or unregistered students?
**Answer:**  
In `module5/face_matcher.py`, if the highest cosine similarity across all enrolled students is strictly below `cosine_threshold` (`0.70`), `FaceMatcher.match_embedding` sets `student_id = "UNKNOWN"` and `is_known = False`.  
In `module7/routers/recognition.py`, `_to_face_result` explicitly checks `if mark and match.is_known:` — guaranteeing that unknown faces are **never** written to the `attendance` table, while still appearing in the kiosk UI response with bounding box coordinates so the kiosk can draw a visual alert.

---

### Q6. How do you protect student privacy and biometric data?
**Answer:**  
Implemented across `module6/` and `module9/`:
1. **Zero Raw Image Retention**: Cropped facial photos are processed in volatile memory solely to extract the 512-d numerical embedding and are discarded immediately afterward.
2. **Irreversible Representation**: It is mathematically infeasible to reconstruct a facial photograph from a normalized 512-d embedding vector.
3. **Biometric Integrity (`BiometricSigner`)**: `module9/biometric_crypto.py` provides HMAC-SHA256 signing binding a `student_id` to its embedding bytes to detect out-of-band database tampering.
4. **Right to Erasure**: `DELETE /students/{student_id}` triggers `ON DELETE CASCADE` on `attendance` and unregisters the student from the in-memory `FaceMatcher` gallery.
5. **Authentication & RBAC**: `bcrypt` (12 rounds) password hashing, `PyJWT` (`HS256`) tokens, role enforcement (`admin`, `teacher`, `kiosk`), and defense-in-depth HTTP headers via `SecurityHeadersMiddleware`.

---

### Q7. Why did you choose FastAPI over Flask or Django?
**Answer:**  
- **Automatic Data Validation**: Pydantic v2 schemas (`module7/schemas.py`, `module9/schemas.py`) validate payloads (e.g., 512-d embedding vector length, semester bounds `1..12`, role enums) automatically.
- **Built-in OpenAPI / Swagger UI**: Interactive API testing at `/docs` without extra plugins.
- **High Performance & Dependency Injection**: Clean `Depends(...)` injection for database state (`get_state`) and JWT role checks (`RoleChecker`), plus seamless mounting of the Module 8 static SPA at `/dashboard/`.

---

### Q8. How did you verify accuracy and system reliability without requiring constant manual camera testing?
**Answer:**  
In `module10/`, we built a procedural synthetic face and environment generator (`synthetic_data.py`) and automated test suites (`tests/test_module10_*.py`) covering:
- Haar cascade & quality gates (dark, bright, blurred, invalid dimensions).
- Lighting sensitivity (`0.75x`, `1.25x`) and affine head-tilt invariance ($\pm 10^\circ$).
- Impostor and Gaussian noise rejection, plus FAR/FRR computation (`RobustnessBenchmark`).
- Full end-to-end API lifecycle and 10-request burst concurrency deduplication stress tests.
All **92 automated tests** across Modules 4–10 run deterministically via `pytest`.
