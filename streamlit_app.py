"""
Face Attendance — Streamlit Cloud & Local App Entrypoint

Connects directly to the project's SQLite database (data/attendance.db with all
pre-enrolled students) and executes the full computer-vision pipeline:
  Haar Detection (Module 2) -> Preprocessing & Quality (Module 3)
  -> FaceNet Embeddings (Module 4) -> Cosine Matching (Module 5)
  -> Attendance Database & Reports (Module 6 & Module 7 crud)
"""

import csv
import io
from datetime import date, datetime
from typing import List

import cv2
import numpy as np
import streamlit as st

from module2.harr_classifier import detect_faces
from module3.face_preprocessing import preprocess_face
from module3.face_quality import validate_face_image
from module3.student import Student as StudentRules
from module5.face_matcher import FaceMatcher
from module6.attendance_manager import AttendanceManager
from module7 import crud

st.set_page_config(
    page_title="Face Attendance — AI Attendance System",
    page_icon="📸",
    layout="wide",
)


@st.cache_resource
def get_services():
    """Initialize database manager and FaceMatcher once per server process."""
    manager = AttendanceManager()
    matcher = FaceMatcher(cosine_threshold=0.70)
    gallery = manager.load_all_registered_embeddings()
    if gallery:
        matcher.register_students(gallery)
    return manager, matcher


def reload_gallery(manager: AttendanceManager, matcher: FaceMatcher) -> int:
    """Refresh in-memory FaceMatcher embeddings from database."""
    matcher.registered_embeddings.clear()
    gallery = manager.load_all_registered_embeddings()
    if gallery:
        matcher.register_students(gallery)
    else:
        matcher._update_gallery_cache()
    return len(matcher.registered_embeddings)


def bytes_to_bgr(raw_bytes: bytes) -> np.ndarray:
    """Decode uploaded/captured image bytes into an OpenCV BGR array."""
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image.")
    return img


def records_to_csv(rows: List[dict], fieldnames: List[str]) -> str:
    """Serialize list of dicts to UTF-8 CSV text."""
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


manager, matcher = get_services()
students_all = crud.list_students(manager, limit=500)
today_records = manager.get_daily_attendance(target_date=date.today())
total_enrolled = len(students_all)
present_today = len(today_records)
absent_today = max(0, total_enrolled - present_today)
attendance_rate = round((present_today / total_enrolled) * 100, 1) if total_enrolled else 0.0

# Header & KPI Cards
st.title("📸 Face Attendance — AI Recognition System")
st.caption("Powered by OpenCV Haar Cascade, FaceNet (InceptionResnetV1), and SQLAlchemy")

kpi1, kpi2, kpi3, kpi4 = st.columns(4)
kpi1.metric("Total Enrolled", total_enrolled)
kpi2.metric("Present Today", present_today)
kpi3.metric("Absent Today", absent_today)
kpi4.metric("Attendance Rate", f"{attendance_rate}%")

tab_kiosk, tab_today, tab_directory, tab_enroll, tab_monthly = st.tabs(
    [
        "📷 Live Attendance Kiosk",
        "📋 Today's Attendance",
        "👥 Student Directory",
        "➕ Enroll Student",
        "📊 Monthly Analytics",
    ]
)

# ==================== TAB 1: LIVE ATTENDANCE KIOSK ====================
with tab_kiosk:
    st.subheader("Live Camera Attendance Scan")
    col_cam, col_res = st.columns([3, 2])

    with col_cam:
        cam_photo = st.camera_input("Capture classroom / student photo")
        uploaded_scan = st.file_uploader(
            "Or upload a photo to recognize",
            type=["jpg", "jpeg", "png"],
            key="kiosk_upload",
        )
        mark_enabled = st.checkbox("Automatically mark attendance on match", value=True)

    active_image = cam_photo or uploaded_scan
    with col_res:
        st.markdown("### Recognition Results")
        if active_image is None:
            st.info(
                f"Gallery ready with **{len(matcher.registered_embeddings)}** enrolled face profiles. "
                "Take a webcam snapshot or upload an image to mark attendance."
            )
        else:
            try:
                bgr_frame = bytes_to_bgr(active_image.getvalue())
                with st.spinner("Detecting faces and matching against gallery..."):
                    matches = matcher.match_frame(bgr_frame)

                if not matches:
                    st.warning("No faces detected in the frame. Move closer or improve lighting.")
                else:
                    annotated = FaceMatcher.draw_matches(bgr_frame, matches)
                    st.image(
                        cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                        caption=f"Detected {len(matches)} face(s)",
                        use_container_width=True,
                    )

                    for m in matches:
                        if m.is_known:
                            if mark_enabled:
                                ok, msg, _ = manager.mark_attendance(
                                    m.student_id, confidence=m.confidence
                                )
                                if ok:
                                    st.success(
                                        f"✅ Marked Present: **{m.student_id}** "
                                        f"({m.confidence * 100:.1f}% match)"
                                    )
                                else:
                                    st.info(
                                        f"ℹ️ **{m.student_id}** ({m.confidence * 100:.1f}%): {msg}"
                                    )
                            else:
                                st.success(
                                    f"Matched: **{m.student_id}** ({m.confidence * 100:.1f}%)"
                                )
                        else:
                            st.error(
                                f"⚠️ **Unknown Person** (best similarity: {m.confidence * 100:.1f}%)"
                            )
            except Exception as exc:
                st.error(f"Recognition error: {exc}")

# ==================== TAB 2: TODAY'S ATTENDANCE ====================
with tab_today:
    st.subheader("Daily Attendance Log")
    f_col1, f_col2 = st.columns(2)
    selected_date = f_col1.date_input("Date", value=date.today())
    departments = sorted({s["department"] for s in students_all})
    selected_dept = f_col2.selectbox("Department", ["All"] + departments, key="today_dept")

    dept_arg = None if selected_dept == "All" else selected_dept
    daily_rows = manager.get_daily_attendance(target_date=selected_date, department=dept_arg)

    if daily_rows:
        st.dataframe(daily_rows, use_container_width=True)
        csv_data = records_to_csv(
            daily_rows,
            ["student_id", "student_name", "department", "semester", "date", "time", "status", "confidence"],
        )
        st.download_button(
            "📥 Export Daily CSV",
            data=csv_data,
            file_name=f"attendance_{selected_date}.csv",
            mime="text/csv",
        )
    else:
        st.info(f"No attendance records found for {selected_date}.")

    with st.expander("Manual Attendance Override"):
        if students_all:
            student_options = [f"{s['student_id']} — {s['name']}" for s in students_all]
            picked = st.selectbox("Select Student", student_options)
            manual_status = st.selectbox("Status", ["Present", "Late"])
            if st.button("Mark Attendance Manually"):
                sid = picked.split(" — ")[0]
                ok, msg, _ = manager.mark_attendance(sid, target_date=selected_date, status=manual_status)
                if ok:
                    st.success(msg)
                    st.rerun()
                else:
                    st.warning(msg)

# ==================== TAB 3: STUDENT DIRECTORY ====================
with tab_directory:
    st.subheader("Enrolled Students Directory")
    d_col1, d_col2 = st.columns(2)
    search_term = d_col1.text_input("Search by Student ID or Name", "")
    dir_dept = d_col2.selectbox("Filter Department", ["All"] + departments, key="dir_dept")

    filtered_students = [
        s
        for s in students_all
        if (dir_dept == "All" or s["department"] == dir_dept)
        and (
            not search_term
            or search_term.lower() in s["student_id"].lower()
            or search_term.lower() in s["name"].lower()
        )
    ]

    st.dataframe(filtered_students, use_container_width=True)

    if filtered_students:
        act_col1, act_col2 = st.columns(2)
        target_sid = act_col1.selectbox(
            "Inspect or Manage Student",
            [s["student_id"] for s in filtered_students],
        )
        if act_col1.button("View Attendance History"):
            hist = manager.get_student_attendance_history(target_sid)
            if hist:
                st.dataframe(hist, use_container_width=True)
            else:
                st.info(f"No attendance history yet for {target_sid}.")

        if act_col2.button("🗑️ Delete Selected Student", type="secondary"):
            if crud.delete_student(manager, target_sid):
                reload_gallery(manager, matcher)
                st.success(f"Deleted {target_sid} and reloaded gallery.")
                st.rerun()

# ==================== TAB 4: ENROLL STUDENT ====================
with tab_enroll:
    st.subheader("Register Student & Enroll Facial Biometrics")
    if "enroll_cam_blobs" not in st.session_state:
        st.session_state.enroll_cam_blobs = []

    with st.form("enroll_meta"):
        e_col1, e_col2 = st.columns(2)
        e_id = e_col1.text_input("Student ID *", placeholder="e.g. CSE1025")
        e_name = e_col2.text_input("Full Name *", placeholder="e.g. Kunal Tiwari")
        e_dept = e_col1.text_input("Department *", placeholder="e.g. Computer Science")
        e_sem = e_col2.number_input("Semester (1-12) *", min_value=1, max_value=12, value=3)
        uploaded_faces = st.file_uploader(
            "Upload 3 or more clear face photos (JPG/PNG)",
            type=["jpg", "jpeg", "png"],
            accept_multiple_files=True,
        )
        submit_enroll = st.form_submit_button("Save Student & Enroll Face", type="primary")

    st.markdown("**Or capture samples with webcam (add 3–5 shots):**")
    cam_sample = st.camera_input("Webcam Enrollment Shot", key="enroll_cam")
    c_btn1, c_btn2 = st.columns(2)
    if c_btn1.button("➕ Add Webcam Shot to Queue") and cam_sample is not None:
        st.session_state.enroll_cam_blobs.append(cam_sample.getvalue())
    if c_btn2.button("Clear Webcam Queue"):
        st.session_state.enroll_cam_blobs = []
    st.caption(f"Queued webcam shots: {len(st.session_state.enroll_cam_blobs)}")

    if submit_enroll:
        try:
            rules = StudentRules(
                student_id=e_id,
                name=e_name,
                department=e_dept,
                semester=int(e_sem),
            )
            raw_samples = [f.getvalue() for f in (uploaded_faces or [])] + list(
                st.session_state.enroll_cam_blobs
            )
            crops, rejected = [], []
            for idx, raw in enumerate(raw_samples, start=1):
                try:
                    frame = bytes_to_bgr(raw)
                except ValueError as err:
                    rejected.append(f"Sample #{idx}: {err}")
                    continue

                faces = detect_faces(frame)
                if len(faces) != 1:
                    rejected.append(f"Sample #{idx}: detected {len(faces)} faces (need exactly 1).")
                    continue

                face = preprocess_face(frame, faces[0], size=(160, 160), padding=0.15)
                ok, msg = validate_face_image(face)
                if not ok:
                    rejected.append(f"Sample #{idx}: {msg}")
                    continue
                crops.append(face)

            if len(crops) < 3:
                st.error(f"Need at least 3 valid face samples, got {len(crops)}.")
                for reason in rejected:
                    st.warning(reason)
            else:
                with st.spinner("Generating FaceNet embedding..."):
                    rep = matcher.generator.generate_student_representation(crops)
                    manager.register_student(embedding=rep, **rules.to_dict())
                    count = reload_gallery(manager, matcher)
                    st.session_state.enroll_cam_blobs = []
                st.success(
                    f"🎉 Student {rules.student_id} enrolled using {len(crops)} sample(s)! "
                    f"Active gallery size: {count}"
                )
        except ValueError as err:
            st.error(f"Validation error: {err}")

# ==================== TAB 5: MONTHLY ANALYTICS ====================
with tab_monthly:
    st.subheader("Monthly Attendance Percentage & Defaulters")
    now = datetime.now()
    m_col1, m_col2, m_col3 = st.columns(3)
    sel_month = m_col1.selectbox("Month", list(range(1, 13)), index=now.month - 1)
    sel_year = m_col2.number_input("Year", min_value=2020, max_value=2100, value=now.year)
    min_pct = m_col3.slider("Defaulter Threshold (%)", min_value=50, max_value=95, value=75)

    summary = manager.get_monthly_attendance_summary(int(sel_year), int(sel_month))
    if summary:
        st.dataframe(summary, use_container_width=True)
        defaulters = [row for row in summary if row["attendance_percentage"] < min_pct]
        if defaulters:
            st.warning(f"⚠️ {len(defaulters)} student(s) below {min_pct}% attendance:")
            st.dataframe(defaulters, use_container_width=True)
        else:
            st.success(f"All students meet the {min_pct}% attendance requirement!")

        monthly_csv = records_to_csv(
            summary,
            [
                "student_id",
                "name",
                "department",
                "semester",
                "total_active_days",
                "present_days",
                "attendance_percentage",
            ],
        )
        st.download_button(
            "📥 Export Monthly Report CSV",
            data=monthly_csv,
            file_name=f"monthly_attendance_{sel_year}_{sel_month:02d}.csv",
            mime="text/csv",
        )
    else:
        st.info("No students registered for monthly report.")
