#!/bin/sh
set -e

echo "[Module 12] Initializing Face Attendance Backend..."
echo "[Module 12] Ensuring database tables and initial admin exist..."

python -c "from module6.attendance_manager import AttendanceManager; AttendanceManager()"

echo "[Module 12] Starting Uvicorn ASGI server on 0.0.0.0:${PORT:-8000}..."
exec uvicorn module7.app:create_app --factory --host 0.0.0.0 --port "${PORT:-8000}" --workers "${UVICORN_WORKERS:-1}"
