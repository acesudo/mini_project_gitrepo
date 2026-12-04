"""
Face Attendance — Real-Time Streamlit Cloud & Local App

Features:
- Continuous real-time browser webcam streaming via streamlit-camera-input-live
  (zero STUN/TURN firewall issues, no manual photo button clicks)
- Live annotated bounding boxes showing Student Name, Roll No, Section/Department, and Confidence
- Automatic duplicate-safe daily attendance marking in SQLite/PostgreSQL
- Clean modern layout across Live Kiosk, Today's Attendance, Student Directory, Enrollment, and Analytics
"""

import csv
import io
import threading
from datetime import date, datetime
from typing import Any, Dict, List

import cv2
import numpy as np
import streamlit as st
from camera_input_live import camera_input_live

from module2.harr_classifier import detect_faces
from module3.face_preprocessing import preprocess_face
from module3.face_quality import validate_face_image
from module3.student import Student as StudentRules
from module5.face_matcher import FaceMatcher, MatchResult
from module6.attendance_manager import AttendanceManager
from module7 import crud

st.set_page_config(
    page_title="Face Attendance — AI Recognition System",
    page_icon="📸",
    layout="wide",
)

# Clean UI polish
st.markdown(
    """
    <style>
      .block-container { padding-top: 1.4rem; padding-bottom: 2rem; }
      div[data-testid="stMetric"] {
        background: rgba(255, 255, 255, 0.04);
        border: 1px solid rgba(148, 163, 184, 0.22);
        border-radius: 12px;
        padding: 0.85rem 1rem;
      }
      .student-card {
        border-radius: 12px;
        padding: 0.85rem 1rem;
        margin-bottom: 0.65rem;
        border: 1px solid rgba(148, 163, 184, 0.25);
        background: rgba(15, 23, 42, 0.35);
      }
      .student-card.known { border-left: 4px solid #10b981; }
      .student-card.unknown { border-left: 4px solid #ef4444; }
      .student-name { font-size: 1.05rem; font-weight: 700; margin-bottom: 0.2rem; }
      .student-meta { font-size: 0.85rem; opacity: 0.88; line-height: 1.45; }
      .pill {
        display: inline-block;
        padding: 0.15rem 0.55rem;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
        margin-top: 0.4rem;
      }
      .pill-green { background: rgba(16, 185, 129, 0.18); color: #34d399; }
      .pill-amber { background: rgba(245, 158, 11, 0.18); color: #fbbf24; }
      .pill-red { background: rgba(239, 68, 68, 0.18); color: #f87171; }
    </style>
    """,
    unsafe_allow_html=True,
)


class SharedLiveState:
    """Container preserving recent detections and today's marked-attendance cache."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.recent_detections: List[Dict[str, Any]] = []
        self.marked_cache_date: date = date.today()
        self.marked_today: set = set()


@st.cache_resource
def get_services():
    """Initialize AttendanceManager, FaceMatcher, and live state once per server process."""
    manager = AttendanceManager()
    matcher = FaceMatcher(cosine_threshold=0.70)
    # Pre-warm FaceNet weights once at startup so the first camera scan doesn't stall
    _ = matcher.generator
    gallery = manager.load_all_registered_embeddings()
    if gallery:
        matcher.register_students(gallery)
    live_state = SharedLiveState()
    return manager, matcher, live_state


def get_students_map(manager: AttendanceManager) -> Dict[str, Dict[str, Any]]:
    """Return {student_id: student_dict} for Name/RollNo/Section rendering."""
    return {s["student_id"]: s for s in crud.list_students(manager, limit=500)}


def reload_gallery(manager: AttendanceManager, matcher: FaceMatcher) -> int:
    """Refresh in-memory FaceMatcher embeddings from database."""
    matcher.registered_embeddings.clear()
    gallery = manager.load_all_registered_embeddings()
    if gallery:
        matcher.register_students(gallery)
    else:
        matcher._update_gallery_cache()
    return len(matcher.registered_embeddings)


def bytes_to_bgr(raw_bytes: bytes, max_width: int = 420) -> np.ndarray:
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image.")
    h, w = img.shape[:2]
    if max_width and w > max_width:
        scale = max_width / float(w)
        img = cv2.resize(img, (max_width, int(h * scale)), interpolation=cv2.INTER_AREA)
    return img


def records_to_csv(rows: List[dict], fieldnames: List[str]) -> str:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


def draw_clean_overlay(
    frame: np.ndarray,
    matches: List[MatchResult],
    students_map: Dict[str, Dict[str, Any]],
) -> np.ndarray:
    """Draw clean bounding boxes with Name, Roll No, and Dept/Sem directly on frame."""
    output = frame.copy()
    for m in matches:
        if m.bbox is None:
            continue
        x, y, w, h = m.bbox
        if m.is_known:
            info = students_map.get(m.student_id, {})
            name = info.get("name", m.student_id)
            dept = info.get("department", "")
            sem = info.get("semester", "")
            color = (16, 185, 129)[::-1]  # BGR emerald green
            line1 = f"{name} ({m.confidence * 100:.0f}%)"
            line2 = f"{m.student_id} | {dept} S{sem}".strip(" |")
        else:
            color = (239, 68, 68)[::-1]  # BGR red
            line1 = f"Unknown ({m.confidence * 100:.0f}%)"
            line2 = "Unregistered"

        cv2.rectangle(output, (x, y), (x + w, y + h), color, 2)

        font = cv2.FONT_HERSHEY_SIMPLEX
        (w1, h1), _ = cv2.getTextSize(line1, font, 0.55, 2)
        (w2, h2), _ = cv2.getTextSize(line2, font, 0.45, 1)
        box_w = max(w1, w2) + 14
        box_h = h1 + h2 + 16
        top_y = max(0, y - box_h)

        cv2.rectangle(output, (x, top_y), (x + box_w, top_y + box_h), color, cv2.FILLED)
        cv2.putText(output, line1, (x + 6, top_y + h1 + 4), font, 0.55, (255, 255, 255), 2)
        cv2.putText(output, line2, (x + 6, top_y + h1 + h2 + 10), font, 0.45, (240, 240, 240), 1)
    return output


def process_and_mark(
    bgr_frame: np.ndarray,
    manager: AttendanceManager,
    matcher: FaceMatcher,
    students_map: Dict[str, Dict[str, Any]],
    live_state: SharedLiveState,
    mark_attendance: bool = True,
) -> List[MatchResult]:
    """Run face matching and persist attendance safely."""
    matches = matcher.match_frame(bgr_frame)
    today = date.today()

    with live_state.lock:
        if live_state.marked_cache_date != today:
            live_state.marked_cache_date = today
            live_state.marked_today.clear()

        entries: List[Dict[str, Any]] = []
        for m in matches:
            if m.is_known:
                info = students_map.get(m.student_id, {})
                status_label = "Detected"
                if mark_attendance:
                    if m.student_id in live_state.marked_today:
                        status_label = "Already Marked Today"
                    else:
                        ok, _, _ = manager.mark_attendance(m.student_id, confidence=m.confidence)
                        live_state.marked_today.add(m.student_id)
                        status_label = "Marked Present" if ok else "Already Marked Today"
                entries.append(
                    {
                        "is_known": True,
                        "student_id": m.student_id,
                        "name": info.get("name", m.student_id),
                        "department": info.get("department", "—"),
                        "semester": info.get("semester", "—"),
                        "confidence": round(m.confidence * 100, 1),
                        "status": status_label,
                        "timestamp": datetime.now().strftime("%H:%M:%S"),
                    }
                )
            else:
                entries.append(
                    {
                        "is_known": False,
                        "student_id": "UNKNOWN",
                        "name": "Unregistered Visitor",
                        "department": "—",
                        "semester": "—",
                        "confidence": round(m.confidence * 100, 1),
                        "status": "Not Marked",
                        "timestamp": datetime.now().strftime("%H:%M:%S"),
                    }
                )

        if entries:
            live_state.recent_detections = (entries + live_state.recent_detections)[:6]

    return matches


manager, matcher, live_state = get_services()
students_all = crud.list_students(manager, limit=500)
students_map = {s["student_id"]: s for s in students_all}
today_records = manager.get_daily_attendance(target_date=date.today())

total_enrolled = len(students_all)
present_today = len(today_records)
absent_today = max(0, total_enrolled - present_today)
attendance_rate = round((present_today / total_enrolled) * 100, 1) if total_enrolled else 0.0

# Header & KPI Cards
st.title("📸 Face Attendance")
st.caption("Real-time AI classroom attendance • OpenCV + FaceNet + SQLAlchemy")

kpi1, kpi2, kpi3, kpi4 = st.columns(4)
kpi1.metric("Total Enrolled", total_enrolled)
kpi2.metric("Present Today", present_today)
kpi3.metric("Absent Today", absent_today)
kpi4.metric("Attendance Rate", f"{attendance_rate}%")

tab_kiosk, tab_today, tab_directory, tab_enroll, tab_monthly = st.tabs(
    [
        "📷 Live Video Kiosk",
        "📋 Today's Attendance",
        "👥 Student Directory",
        "➕ Enroll Student",
        "📊 Monthly Analytics",
    ]
)

# ==================== TAB 1: REAL-TIME LIVE VIDEO KIOSK ====================
with tab_kiosk:
    @st.fragment
    def render_live_kiosk():
        col_cam, col_res = st.columns([3, 2], gap="large")

        latest_annotated_rgb = None
        with col_cam:
            c_hdr, c_opt = st.columns([2, 1])
            c_hdr.subheader("Real-Time Camera Stream")
            interval_sec = c_opt.select_slider(
                "Scan speed",
                options=[1.5, 2.5, 3.5, 5.0],
                value=2.5,
                format_func=lambda v: f"Every {v}s",
            )

            live_frame = camera_input_live(
                debounce=int(interval_sec * 1000),
                height=340,
                width=480,
                show_controls=True,
                start_label="Start Live Camera",
                stop_label="Pause Camera",
                key="live_kiosk_cam",
            )

            show_snapshot = st.checkbox("Show bounding-box snapshot preview", value=False)

            if live_frame is not None:
                try:
                    bgr_img = bytes_to_bgr(live_frame.getvalue(), max_width=400)
                    matches = process_and_mark(
                        bgr_img, manager, matcher, students_map, live_state, mark_attendance=True
                    )
                    if matches and show_snapshot:
                        annotated = draw_clean_overlay(bgr_img, matches, students_map)
                        latest_annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                except Exception as exc:
                    st.error(f"Recognition error: {exc}")

            with st.expander("Or upload an image instead"):
                fallback_file = st.file_uploader(
                    "Upload student or classroom photo",
                    type=["jpg", "jpeg", "png"],
                    key="kiosk_upload",
                )
                if fallback_file is not None:
                    try:
                        bgr_img = bytes_to_bgr(fallback_file.getvalue(), max_width=480)
                        with st.spinner("Recognizing..."):
                            matches = process_and_mark(
                                bgr_img, manager, matcher, students_map, live_state, mark_attendance=True
                            )
                        annotated = draw_clean_overlay(bgr_img, matches, students_map)
                        latest_annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                    except Exception as exc:
                        st.error(f"Could not process image: {exc}")

        with col_res:
            hdr1, hdr2 = st.columns([3, 1])
            hdr1.subheader("Live Recognition")
            if hdr2.button("Clear", use_container_width=True):
                with live_state.lock:
                    live_state.recent_detections.clear()

            if latest_annotated_rgb is not None:
                st.image(latest_annotated_rgb, caption="Latest Detection", width=300)

            with live_state.lock:
                items = list(live_state.recent_detections)

            if not items:
                st.info(
                    f"Gallery ready with **{len(matcher.registered_embeddings)}** enrolled profiles. "
                    f"Recognition runs automatically every {interval_sec}s."
                )
            else:
                for d in items:
                    card_cls = "known" if d["is_known"] else "unknown"
                    if d["status"] == "Marked Present":
                        pill_cls = "pill-green"
                    elif d["status"] == "Already Marked Today":
                        pill_cls = "pill-amber"
                    else:
                        pill_cls = "pill-red"

                    st.markdown(
                        f"""
                        <div class="student-card {card_cls}">
                          <div class="student-name">{d['name']}</div>
                          <div class="student-meta">
                            <strong>Roll No:</strong> {d['student_id']}<br/>
                            <strong>Section / Dept:</strong> {d['department']} &bull; <strong>Sem:</strong> {d['semester']}<br/>
                            <strong>Match:</strong> {d['confidence']}% &bull; <strong>Time:</strong> {d['timestamp']}
                          </div>
                          <span class="pill {pill_cls}">{d['status']}</span>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

    render_live_kiosk()

# ==================== TAB 2: TODAY'S ATTENDANCE ====================
with tab_today:
    st.subheader("Daily Attendance Log")
    f_col1, f_col2 = st.columns(2)
    selected_date = f_col1.date_input("Date", value=date.today())
    departments = sorted({s["department"] for s in students_all})
    selected_dept = f_col2.selectbox("Section / Department", ["All"] + departments, key="today_dept")

    dept_arg = None if selected_dept == "All" else selected_dept
    daily_rows = manager.get_daily_attendance(target_date=selected_date, department=dept_arg)

    if daily_rows:
        display_rows = [
            {
                "Roll No": r["student_id"],
                "Student Name": r.get("student_name") or "—",
                "Section / Dept": r.get("department") or "—",
                "Semester": r.get("semester") or "—",
                "Time": r.get("time") or "—",
                "Status": r["status"],
                "Confidence": f"{r['confidence'] * 100:.1f}%" if r.get("confidence") else "Manual",
            }
            for r in daily_rows
        ]
        st.dataframe(display_rows, use_container_width=True, hide_index=True)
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
            student_options = [
                f"{s['student_id']} — {s['name']} ({s['department']}, Sem {s['semester']})"
                for s in students_all
            ]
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
    search_term = d_col1.text_input("Search by Roll No or Name", "")
    dir_dept = d_col2.selectbox("Filter Section / Department", ["All"] + departments, key="dir_dept")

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

    if filtered_students:
        dir_display = [
            {
                "Roll No": s["student_id"],
                "Name": s["name"],
                "Section / Dept": s["department"],
                "Semester": s["semester"],
                "Face Enrolled": "Yes" if s["has_embedding"] else "No",
            }
            for s in filtered_students
        ]
        st.dataframe(dir_display, use_container_width=True, hide_index=True)

        act_col1, act_col2 = st.columns(2)
        target_sid = act_col1.selectbox(
            "Select Student (Roll No)",
            [s["student_id"] for s in filtered_students],
        )
        if act_col1.button("View Attendance History"):
            hist = manager.get_student_attendance_history(target_sid)
            if hist:
                st.dataframe(hist, use_container_width=True, hide_index=True)
            else:
                st.info(f"No attendance history yet for {target_sid}.")

        if act_col2.button("🗑️ Delete Selected Student", type="secondary"):
            if crud.delete_student(manager, target_sid):
                reload_gallery(manager, matcher)
                st.success(f"Deleted {target_sid} and updated gallery.")
                st.rerun()
    else:
        st.info("No matching students found.")

# ==================== TAB 4: ENROLL STUDENT ====================
with tab_enroll:
    st.subheader("Register Student & Enroll Facial Biometrics")
    if "enroll_cam_blobs" not in st.session_state:
        st.session_state.enroll_cam_blobs = []

    with st.form("enroll_meta"):
        e_col1, e_col2 = st.columns(2)
        e_id = e_col1.text_input("Roll No / Student ID *", placeholder="e.g. CSE12515500241")
        e_name = e_col2.text_input("Full Name *", placeholder="e.g. Kunal Tiwari")
        e_dept = e_col1.text_input("Section / Department *", placeholder="e.g. Computer Science (AIML)")
        e_sem = e_col2.number_input("Semester (1-12) *", min_value=1, max_value=12, value=3)
        uploaded_faces = st.file_uploader(
            "Upload 3 or more clear face photos (JPG/PNG)",
            type=["jpg", "jpeg", "png"],
            accept_multiple_files=True,
        )
        submit_enroll = st.form_submit_button("Save Student & Enroll Face", type="primary")

    with st.expander("Or capture enrollment samples via webcam"):
        cam_sample = st.camera_input("Webcam Enrollment Shot", key="enroll_cam")
        c_btn1, c_btn2 = st.columns(2)
        if c_btn1.button("➕ Add Webcam Shot to Queue") and cam_sample is not None:
            st.session_state.enroll_cam_blobs.append(cam_sample.getvalue())
        if c_btn2.button("Clear Queue"):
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
                    f"🎉 Enrolled {rules.name} ({rules.student_id}) with {len(crops)} samples! "
                    f"Active gallery: {count}"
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
        st.dataframe(summary, use_container_width=True, hide_index=True)
        defaulters = [row for row in summary if row["attendance_percentage"] < min_pct]
        if defaulters:
            st.warning(f"⚠️ {len(defaulters)} student(s) below {min_pct}% attendance:")
            st.dataframe(defaulters, use_container_width=True, hide_index=True)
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
