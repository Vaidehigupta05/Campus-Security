
from __future__ import annotations

import json
import hmac
import sqlite3
from pathlib import Path
from datetime import datetime, timezone

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

from src.analytics.config import AnalyticsConfig
from src.analytics.engine import CampusIntrusionEngine
from src.analytics.rules import validate_and_build_polygon
from src.alerts.pipeline import AlertPipeline
from src.security.audit_log import TamperEvidentAuditLog
from src.security.validation import (
    validate_identifier,
    clamp_polygon_to_frame,
    resolve_safe_snapshot_path,
)

from src.ui.components import (
    load_custom_css,
    page_header,
    section_title,
    metric_card,
    status_badge,
)


# ==========================================================
# 1. APPLICATION CONFIGURATION
# ==========================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

STORAGE_DIR = ROOT_DIR / "storage"
ZONE_DIR = STORAGE_DIR / "zones"
SNAPSHOT_DIR = STORAGE_DIR / "snapshots"
DB_PATH = STORAGE_DIR / "alerts.db"
AUDIT_PATH = STORAGE_DIR / "audit.jsonl"
MODEL_PATH = ROOT_DIR / "yolov8n.pt"
OUTPUT_DIR = ROOT_DIR / "outputs"

for directory in (
    STORAGE_DIR,
    ZONE_DIR,
    SNAPSHOT_DIR,
    OUTPUT_DIR,
):
    directory.mkdir(parents=True, exist_ok=True)

st.set_page_config(
    page_title="Campus Security",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

load_custom_css()


# ==========================================================
# 2. SESSION STATE
# ==========================================================

DEFAULT_STATE = {
    "authenticated": False,
    "username": None,
    "role": None,
    "page": "Overview",
    "last_inference": None,
    "last_output": None,
    "last_events": [],
}

for key, value in DEFAULT_STATE.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ==========================================================
# 3. AUTHENTICATION
# ==========================================================

def get_credentials():
    try:
        auth = st.secrets["auth"]

        return {
            "admin": {
                "username": str(auth["admin_username"]),
                "password": str(auth["admin_password"]),
            },
            "operator": {
                "username": str(auth["operator_username"]),
                "password": str(auth["operator_password"]),
            },
        }

    except (KeyError, FileNotFoundError):
        return {}


def authenticate(username, password):
    credentials = get_credentials()

    if not credentials:
        return None

    for role, account in credentials.items():
        username_matches = hmac.compare_digest(
            username,
            account["username"],
        )

        password_matches = hmac.compare_digest(
            password,
            account["password"],
        )

        if username_matches and password_matches:
            return role

    return None


def logout():
    for key in DEFAULT_STATE:
        st.session_state.pop(key, None)

    st.rerun()


def login_page():
    st.markdown(
        """
        <div style="
            max-width:560px;
            margin:65px auto 20px auto;
            text-align:center;
        ">
            <div style="font-size:48px;">🛡️</div>
            <h1>Campus Security</h1>
            <p style="color:#91a1b4;">
                Intelligent Campus Monitoring System
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        st.subheader("Welcome back")
        st.caption("Sign in to access the security dashboard.")

        username = st.text_input("Username")
        password = st.text_input("Password", type="password")

        if st.button("Sign in", use_container_width=True):
            role = authenticate(username, password)

            if role:
                st.session_state.authenticated = True
                st.session_state.username = username
                st.session_state.role = role
                st.rerun()
            else:
                st.error(
                    "Invalid credentials or authentication "
                    "has not been configured."
                )

    if not get_credentials():
        st.warning(
            "Authentication is not configured. "
            "Create .streamlit/secrets.toml first."
        )


if not st.session_state.authenticated:
    login_page()
    st.stop()


# ==========================================================
# 4. DATABASE MIGRATION
# ==========================================================

def initialize_dashboard_database():
    """
    Add acknowledgement fields without deleting existing alerts.
    Safe to run repeatedly.
    """

    with sqlite3.connect(DB_PATH, timeout=30) as conn:
        columns = {
            row[1]
            for row in conn.execute(
                "PRAGMA table_info(alerts)"
            ).fetchall()
        }

        if not columns:
            raise RuntimeError(
                "Alerts table does not exist. "
                "Initialize AlertPipeline first."
            )

        migrations = {
            "ack_status": (
                "ALTER TABLE alerts "
                "ADD COLUMN ack_status TEXT NOT NULL DEFAULT 'PENDING'"
            ),
            "acknowledged_by": (
                "ALTER TABLE alerts "
                "ADD COLUMN acknowledged_by TEXT"
            ),
            "acknowledged_at": (
                "ALTER TABLE alerts "
                "ADD COLUMN acknowledged_at TEXT"
            ),
        }

        for column, statement in migrations.items():
            if column not in columns:
                conn.execute(statement)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_alerts_ack_status
            ON alerts(ack_status)
        """)


# ==========================================================
# 5. BACKEND INITIALIZATION
# ==========================================================

@st.cache_resource
def get_engine():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"YOLO model not found: {MODEL_PATH}"
        )

    config = AnalyticsConfig(
        model_path=str(MODEL_PATH),
        zone_points=[],
    )

    return CampusIntrusionEngine(config)


@st.cache_resource
def get_alert_pipeline():
    audit_log = TamperEvidentAuditLog(AUDIT_PATH)

    pipeline = AlertPipeline(
        db_path=DB_PATH,
        snapshot_dir=SNAPSHOT_DIR,
        cooldown_seconds=10.0,
        audit_log=audit_log,
    )

    initialize_dashboard_database()

    return pipeline


def get_audit_log():
    return TamperEvidentAuditLog(AUDIT_PATH)


def get_audit_status():
    return get_audit_log().verify()


def get_alert_data(limit=500):
    get_alert_pipeline()

    with sqlite3.connect(DB_PATH, timeout=30) as conn:
        conn.row_factory = sqlite3.Row

        rows = conn.execute(
            """
            SELECT *
            FROM alerts
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()

    return [dict(row) for row in rows]


# ==========================================================
# 6. ALERT ACKNOWLEDGEMENT
# ==========================================================

def acknowledge_alert(alert_id: int, actor: str):
    """
    Mark an alert as acknowledged and record the operator.

    Only admin and operator accounts can acknowledge alerts.
    """

    if st.session_state.role not in ("admin", "operator"):
        raise PermissionError(
            "You are not authorized to acknowledge alerts."
        )

    if isinstance(alert_id, bool) or not isinstance(alert_id, int):
        raise ValueError("Invalid alert ID")

    acknowledged_at = datetime.now(timezone.utc).isoformat()

    with sqlite3.connect(DB_PATH, timeout=30) as conn:
        cursor = conn.execute(
            """
            UPDATE alerts
            SET
                ack_status = 'ACKNOWLEDGED',
                acknowledged_by = ?,
                acknowledged_at = ?
            WHERE id = ?
              AND COALESCE(ack_status, 'PENDING') = 'PENDING'
            """,
            (actor, acknowledged_at, alert_id),
        )

        if cursor.rowcount != 1:
            raise ValueError(
                "Alert not found or already acknowledged."
            )

    # Audit after successful database update.
    # The DB update is not rolled back if the separate audit file fails.
    get_audit_log().append(
        actor=actor,
        action="ALERT_ACKNOWLEDGED",
        details={
            "alert_id": alert_id,
            "acknowledged_at": acknowledged_at,
        },
    )


# ==========================================================
# 7. ZONE MANAGEMENT
# ==========================================================

def get_all_zones():
    zones = []

    for file in sorted(ZONE_DIR.glob("zone_*.json")):
        try:
            payload = json.loads(
                file.read_text(encoding="utf-8")
            )

            zones.append({
                "file": file,
                "zone_name": payload["zone_name"],
                "frame_width": int(payload["frame_width"]),
                "frame_height": int(payload["frame_height"]),
                "points": payload["points"],
            })

        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
        ):
            continue

    return zones


def load_zone_for_frame(engine, frame):
    height, width = frame.shape[:2]

    matching = [
        zone for zone in get_all_zones()
        if (
            zone["frame_width"] == width
            and zone["frame_height"] == height
        )
    ]

    if not matching:
        engine.set_zone(
            [],
            zone_name="No active zone",
        )
        return None

    selected = max(
        matching,
        key=lambda zone: zone["file"].stat().st_mtime,
    )

    points = [
        (float(x), float(y))
        for x, y in selected["points"]
    ]

    engine.set_zone(
        points,
        zone_name=selected["zone_name"],
    )

    return selected["zone_name"]


def save_zone(
    zone_name,
    frame_width,
    frame_height,
    points,
):
    safe_name = validate_identifier(
        zone_name,
        "zone_name",
    )

    clamped = clamp_polygon_to_frame(
        points,
        width=frame_width,
        height=frame_height,
    )

    validate_and_build_polygon(clamped)

    target = resolve_safe_snapshot_path(
        ZONE_DIR,
        f"zone_{safe_name}.json",
    )

    payload = {
        "zone_name": safe_name,
        "frame_width": frame_width,
        "frame_height": frame_height,
        "points": clamped,
    }

    target.write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )

    get_audit_log().append(
        actor=st.session_state.username,
        action="ZONE_SAVED",
        details={
            "zone_name": safe_name,
            "file": target.name,
            "vertex_count": len(clamped),
        },
    )


# ==========================================================
# 8. IMAGE INFERENCE
# ==========================================================

def process_uploaded_image(uploaded_file):
    image = Image.open(uploaded_file).convert("RGB")

    frame = cv2.cvtColor(
        np.array(image),
        cv2.COLOR_RGB2BGR,
    )

    engine = get_engine()

    active_zone = load_zone_for_frame(
        engine,
        frame,
    )

    annotated, events = engine.process_frame(frame)

    pipeline = get_alert_pipeline()

    new_alerts = pipeline.process_events(
        events,
        frame=frame,
        actor=st.session_state.username,
    )

    output_path = OUTPUT_DIR / (
        "dashboard_"
        + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        + ".jpg"
    )

    cv2.imwrite(str(output_path), annotated)

    st.session_state.last_inference = datetime.now()
    st.session_state.last_output = str(output_path)
    st.session_state.last_events = events

    return annotated, events, new_alerts, active_zone


# ==========================================================
# 9. VIDEO INFERENCE
# ==========================================================

def process_uploaded_video(uploaded_file):
    """Process an uploaded video frame by frame and save annotated MP4."""

    video_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    input_path = OUTPUT_DIR / f"uploaded_{video_id}.mp4"
    output_path = OUTPUT_DIR / f"annotated_{video_id}.mp4"

    input_path.write_bytes(uploaded_file.getvalue())

    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        cap.release()
        input_path.unlink(missing_ok=True)
        raise ValueError("Could not open the uploaded MP4 video.")

    writer = None
    progress = st.progress(0)
    status = st.empty()

    frame_count = 0
    total_events = 0
    saved_alert_count = 0
    active_zone = None
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    if not np.isfinite(fps) or fps <= 0:
        fps = 25.0

    engine = get_engine()
    pipeline = get_alert_pipeline()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            if frame_count == 0:
                active_zone = load_zone_for_frame(engine, frame)
                height, width = frame.shape[:2]
                writer = cv2.VideoWriter(
                    str(output_path),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    fps,
                    (width, height),
                )
                if not writer.isOpened():
                    raise RuntimeError("Could not create the annotated MP4 output.")

            annotated_frame, events = engine.process_frame(frame)
            saved_alerts = pipeline.process_events(
                events,
                frame=frame,
                actor=st.session_state.username or "system",
            )

            writer.write(annotated_frame)
            frame_count += 1
            total_events += len(events)
            saved_alert_count += len(saved_alerts)

            if total_frames > 0:
                progress.progress(min(frame_count / total_frames, 1.0))

            if frame_count % 50 == 0:
                status.write(
                    f"Processed {frame_count} of "
                    f"{total_frames if total_frames > 0 else 'unknown'} frames"
                )

        if frame_count == 0:
            raise ValueError("The uploaded video contains no readable frames.")

    finally:
        cap.release()
        if writer is not None:
            writer.release()
        input_path.unlink(missing_ok=True)

    progress.progress(1.0)
    status.success(f"Video processing completed: {frame_count} frames.")

    st.session_state.last_inference = datetime.now()
    st.session_state.last_output = str(output_path)
    st.session_state.last_events = []

    return output_path, frame_count, total_events, saved_alert_count, active_zone, fps


# ==========================================================
# 10. SNAPSHOT SAFETY
# ==========================================================

def get_safe_snapshot(snapshot_value):
    if not snapshot_value:
        return None

    try:
        supplied = Path(str(snapshot_value))

        if supplied.is_absolute():
            candidate = supplied.resolve()
        else:
            candidate = (ROOT_DIR / supplied).resolve()

        root = SNAPSHOT_DIR.resolve()

        if candidate == root or root not in candidate.parents:
            return None

        if not candidate.is_file():
            return None

        return candidate

    except (OSError, ValueError):
        return None


# ==========================================================
# 11. SIDEBAR NAVIGATION
# ==========================================================

with st.sidebar:
    st.markdown(
        """
        <div style="padding:10px 0 20px 0;">
            <div style="font-size:32px;">🛡️</div>
            <h3 style="margin-bottom:0;">CAMPUS SECURITY</h3>
            <p style="font-size:11px;letter-spacing:1px;">
                INTELLIGENT MONITORING
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()
    st.caption("MAIN MENU")

    pages = [
        "Overview",
        "Live Monitoring",
        "Alert Management",
        "Zone Configuration",
        "Snapshot Gallery",
        "Audit & Security",
    ]

    selected_page = st.radio(
        "Navigation",
        pages,
        label_visibility="collapsed",
        key="navigation",
    )

    st.session_state.page = selected_page

    st.divider()
    st.caption("SESSION")
    st.write(st.session_state.username)

    status_badge(
        st.session_state.role.upper(),
        True,
    )

    st.divider()

    if st.button("Sign out", use_container_width=True):
        logout()

    st.caption("Campus Security System · v1.1")


# ==========================================================
# 12. PAGE HEADER
# ==========================================================

page = st.session_state.page

header_titles = {
    "Overview": (
        "Overview",
        "Monitor your campus security operations.",
    ),
    "Live Monitoring": (
        "Live Monitoring",
        "Run detection and inspect camera imagery.",
    ),
    "Alert Management": (
        "Alert Management",
        "Review, acknowledge and investigate security events.",
    ),
    "Zone Configuration": (
        "Zone Configuration",
        "Manage saved restricted security zones.",
    ),
    "Snapshot Gallery": (
        "Snapshot Gallery",
        "Review captured security evidence.",
    ),
    "Audit & Security": (
        "Audit & Security",
        "Monitor audit integrity and security activity.",
    ),
}

title, subtitle = header_titles[page]

page_header(title, subtitle)
st.divider()


# ==========================================================
# 13. OVERVIEW
# ==========================================================

if page == "Overview":

    try:
        alerts = get_alert_data(500)
        zones = get_all_zones()
        audit_valid, audit_message = get_audit_status()

        total_alerts = len(alerts)

        today = datetime.now(timezone.utc).date()

        today_alerts = [
            row for row in alerts
            if str(row.get("timestamp_utc", "")).startswith(
                today.isoformat()
            )
        ]

        pending = sum(
            row.get("ack_status", "PENDING") == "PENDING"
            for row in alerts
        )

        acknowledged = sum(
            row.get("ack_status") == "ACKNOWLEDGED"
            for row in alerts
        )

        intrusion_count = sum(
            row.get("alert_type") == "INTRUSION"
            for row in today_alerts
        )

        c1, c2, c3, c4 = st.columns(4)

        with c1:
            metric_card(
                "Total alerts",
                total_alerts,
                "Recorded database alerts",
            )

        with c2:
            metric_card(
                "Today's alerts",
                len(today_alerts),
                "Events recorded today",
            )

        with c3:
            metric_card(
                "Pending alerts",
                pending,
                "Awaiting acknowledgement",
            )

        with c4:
            metric_card(
                "Restricted zones",
                len(zones),
                "Saved configurations",
            )

        st.write("")

        left, right = st.columns([1.65, 1], gap="large")

        with left:
            with st.container(border=True):
                section_title(
                    "Recent security events",
                    "Latest events from the alert database.",
                )

                if alerts:
                    df = pd.DataFrame(alerts[:10])

                    columns = [
                        col for col in [
                            "id",
                            "timestamp_utc",
                            "alert_type",
                            "track_id",
                            "zone_name",
                            "ack_status",
                        ]
                        if col in df.columns
                    ]

                    st.dataframe(
                        df[columns],
                        use_container_width=True,
                        hide_index=True,
                    )
                else:
                    st.info("No security alerts recorded yet.")

        with right:
            with st.container(border=True):
                section_title(
                    "System health",
                    "Backend integrity checks.",
                )

                status_badge(
                    "AUDIT VERIFIED" if audit_valid
                    else "AUDIT COMPROMISED",
                    audit_valid,
                )

                st.write("")

                st.write(
                    "Alert database: ",
                    "Available" if DB_PATH.exists()
                    else "Not initialized",
                )

                st.write(
                    "YOLO model: ",
                    "Available" if MODEL_PATH.exists()
                    else "Missing",
                )

                st.write("Saved zones:", len(zones))
                st.write("Acknowledged:", acknowledged)
                st.caption(audit_message)

        with st.container(border=True):
            section_title(
                "Alert distribution",
                "Recorded alert categories.",
            )

            if alerts:
                distribution = (
                    pd.DataFrame(alerts)["alert_type"]
                    .value_counts()
                    .rename_axis("Alert type")
                    .reset_index(name="Count")
                )

                st.bar_chart(
                    distribution,
                    x="Alert type",
                    y="Count",
                )
            else:
                st.info("Alert analytics will appear after the first event.")

    except Exception as exc:
        st.error(f"Dashboard initialization failed: {exc}")


# ==========================================================
# 14. LIVE MONITORING
# ==========================================================

elif page == "Live Monitoring":

    st.info(
        "Upload a camera image or an MP4 recording. "
        "Uploaded videos are processed frame by frame; this is not a live CCTV stream."
    )

    with st.container(border=True):
        section_title(
            "Camera security analysis",
            "Run YOLO detection and behavioural analysis on an image or video.",
        )

        uploaded_file = st.file_uploader(
            "Upload camera image or MP4 video",
            type=["jpg", "jpeg", "png", "mp4"],
            key="monitor_upload",
        )

        if uploaded_file is not None:
            extension = Path(uploaded_file.name).suffix.lower()

            if extension == ".mp4":
                st.video(uploaded_file)
            else:
                try:
                    preview = Image.open(uploaded_file).convert("RGB")
                    st.image(
                        preview,
                        caption="Original camera image",
                        use_container_width=True,
                    )
                except Exception as exc:
                    st.error(f"Could not preview the uploaded image: {exc}")

            if st.button(
                "Run security detection",
                type="primary",
                use_container_width=True,
                key="run_uploaded_detection",
            ):
                try:
                    uploaded_file.seek(0)
                    with st.spinner("Running security analysis..."):
                        if extension == ".mp4":
                            (
                                output_path,
                                frame_count,
                                total_events,
                                saved_alert_count,
                                zone,
                                source_fps,
                            ) = process_uploaded_video(uploaded_file)

                            st.success("Video analysis completed.")
                            st.write(f"Active zone: {zone or 'None'}")

                            st.video(output_path.read_bytes())
                            with open(output_path, "rb") as video_file:
                                st.download_button(
                                    "Download annotated video",
                                    data=video_file.read(),
                                    file_name=output_path.name,
                                    mime="video/mp4",
                                    use_container_width=True,
                                )

                            c1, c2, c3 = st.columns(3)
                            c1.metric("Frames processed", frame_count)
                            c2.metric("Behavioural events", total_events)
                            c3.metric("New alerts stored", saved_alert_count)
                            st.caption(f"Source video FPS: {source_fps:.2f}")

                        else:
                            annotated, events, new_alerts, zone = (
                                process_uploaded_image(uploaded_file)
                            )

                            st.success("Image analysis completed.")
                            st.write(f"Active zone: {zone or 'None'}")
                            st.image(
                                cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                                caption="YOLO annotated output",
                                use_container_width=True,
                            )

                            c1, c2 = st.columns(2)
                            c1.metric("Detected events", len(events))
                            c2.metric("New alerts stored", len(new_alerts))

                            if events:
                                st.dataframe(
                                    pd.DataFrame(events),
                                    use_container_width=True,
                                    hide_index=True,
                                )
                            else:
                                st.info("No behavioural alerts were generated.")

                except Exception as exc:
                    st.error(f"Security analysis failed: {exc}")

    if st.session_state.last_output:
        st.caption("Last analysis output: " + st.session_state.last_output)


# ==========================================================
# 15. ALERT MANAGEMENT
# ==========================================================

elif page == "Alert Management":

    try:
        alerts = get_alert_data(1000)

        st.subheader("Alert investigation")

        if not alerts:
            st.info("No alerts available yet.")

        else:
            df = pd.DataFrame(alerts)

            pending_count = sum(
                row.get("ack_status", "PENDING") == "PENDING"
                for row in alerts
            )

            acknowledged_count = sum(
                row.get("ack_status") == "ACKNOWLEDGED"
                for row in alerts
            )

            c1, c2, c3 = st.columns(3)

            c1.metric("Total alerts", len(alerts))
            c2.metric("Pending", pending_count)
            c3.metric("Acknowledged", acknowledged_count)

            st.divider()

            f1, f2, f3 = st.columns(3)

            with f1:
                types = sorted(
                    df["alert_type"].dropna().unique().tolist()
                )

                selected_type = st.selectbox(
                    "Alert type",
                    ["All"] + types,
                )

            with f2:
                statuses = ["All", "PENDING", "ACKNOWLEDGED"]

                selected_status = st.selectbox(
                    "Acknowledgement status",
                    statuses,
                )

            with f3:
                search = st.text_input(
                    "Search zone or track ID"
                )

            filtered = df.copy()

            if selected_type != "All":
                filtered = filtered[
                    filtered["alert_type"] == selected_type
                ]

            if selected_status != "All":
                filtered = filtered[
                    filtered["ack_status"].fillna("PENDING")
                    == selected_status
                ]

            if search:
                mask = filtered.astype(str).apply(
                    lambda col: col.str.contains(
                        search,
                        case=False,
                        na=False,
                        regex=False,
                    )
                ).any(axis=1)

                filtered = filtered[mask]

            st.metric("Matching alerts", len(filtered))

            display_columns = [
                col for col in [
                    "id",
                    "timestamp_utc",
                    "alert_type",
                    "track_id",
                    "zone_name",
                    "speed_px_s",
                    "ack_status",
                    "acknowledged_by",
                    "acknowledged_at",
                ]
                if col in filtered.columns
            ]

            st.dataframe(
                filtered[display_columns],
                use_container_width=True,
                hide_index=True,
            )

            st.divider()

            section_title(
                "Individual alert details",
                "Inspect evidence and acknowledge pending alerts.",
            )

            if not filtered.empty:
                alert_ids = filtered["id"].astype(int).tolist()

                selected_id = st.selectbox(
                    "Select alert ID",
                    alert_ids,
                )

                selected_row = next(
                    row for row in alerts
                    if int(row["id"]) == int(selected_id)
                )

                details_col, evidence_col = st.columns(
                    [1.2, 1],
                    gap="large",
                )

                with details_col:
                    st.markdown("### Alert information")
                    st.write(f"**Alert type:** {selected_row['alert_type']}")
                    st.write(f"**Track ID:** {selected_row['track_id']}")
                    st.write(f"**Zone:** {selected_row.get('zone_name') or 'N/A'}")
                    st.write(f"**Timestamp:** {selected_row['timestamp_utc']}")

                    current_status = selected_row.get("ack_status", "PENDING")
                    st.write(f"**Status:** {current_status}")

                    if current_status == "PENDING":
                        if st.session_state.role in ("admin", "operator"):
                            if st.button(
                                "Acknowledge this alert",
                                type="primary",
                                key=f"ack_alert_{selected_id}",
                            ):
                                try:
                                    acknowledge_alert(
                                        int(selected_id),
                                        st.session_state.username,
                                    )
                                    st.success(f"Alert #{selected_id} acknowledged.")
                                    st.rerun()
                                except Exception as exc:
                                    st.error(f"Could not acknowledge alert: {exc}")
                        else:
                            st.warning("Your role does not permit acknowledgement.")
                    else:
                        st.success("This alert has already been acknowledged.")
                        st.write(
                            "**Acknowledged by:**",
                            selected_row.get("acknowledged_by") or "Unknown",
                        )
                        st.write(
                            "**Acknowledged at:**",
                            selected_row.get("acknowledged_at") or "Unknown",
                        )

                with evidence_col:
                    st.markdown("### Evidence snapshot")
                    snapshot_path = get_safe_snapshot(
                        selected_row.get("snapshot_path")
                    )
                    if snapshot_path:
                        st.image(
                            str(snapshot_path),
                            width=320,
                            caption=f"Evidence for alert #{selected_id}",
                        )
                    else:
                        st.info("No valid snapshot is available for this alert.")


    except Exception as exc:
        st.error(f"Unable to load alerts: {exc}")


# ==========================================================
# 16. ZONE CONFIGURATION
# ==========================================================

elif page == "Zone Configuration":

    zones = get_all_zones()

    st.caption(
        "Zone coordinates are stored relative to their "
        "original camera-frame dimensions."
    )

    if zones:
        st.subheader("Saved restricted zones")

        zone_names = [
            zone["zone_name"]
            for zone in zones
        ]

        selected_zone = st.selectbox(
            "Select zone",
            zone_names,
        )

        zone = next(
            item for item in zones
            if item["zone_name"] == selected_zone
        )

        c1, c2, c3 = st.columns(3)

        c1.metric("Width", zone["frame_width"])
        c2.metric("Height", zone["frame_height"])
        c3.metric("Vertices", len(zone["points"]))

        st.json({
            "zone_name": zone["zone_name"],
            "frame_width": zone["frame_width"],
            "frame_height": zone["frame_height"],
            "points": zone["points"],
        })

    else:
        st.info("No saved restricted zones found.")

    st.divider()

    if st.session_state.role == "admin":

        section_title(
            "Create or update a zone",
            "Enter polygon coordinates in source-frame pixels.",
        )

        with st.form("zone_form"):

            zone_name = st.text_input(
                "Zone name",
                placeholder="ServerRoom",
            )

            frame_width = st.number_input(
                "Frame width",
                min_value=1,
                value=810,
            )

            frame_height = st.number_input(
                "Frame height",
                min_value=1,
                value=1080,
            )

            default_points = json.dumps(
                [
                    [100, 100],
                    [700, 100],
                    [700, 700],
                    [100, 700],
                ],
                indent=2,
            )

            points_text = st.text_area(
                "Polygon vertices (JSON)",
                value=default_points,
                height=180,
            )

            submitted = st.form_submit_button(
                "Validate and save zone",
                use_container_width=True,
            )

            if submitted:
                try:
                    raw_points = json.loads(points_text)

                    if not isinstance(raw_points, list):
                        raise ValueError(
                            "Polygon must be a JSON list."
                        )

                    points = []

                    for point in raw_points:
                        if (
                            not isinstance(point, list)
                            or len(point) != 2
                        ):
                            raise ValueError(
                                "Every vertex must contain exactly two coordinates."
                            )

                        points.append(
                            (float(point[0]), float(point[1]))
                        )

                    save_zone(
                        zone_name=zone_name,
                        frame_width=int(frame_width),
                        frame_height=int(frame_height),
                        points=points,
                    )

                    st.success(
                        f"Zone '{zone_name}' saved successfully."
                    )

                    st.rerun()

                except (
                    ValueError,
                    TypeError,
                    KeyError,
                    IndexError,
                    json.JSONDecodeError,
                ) as exc:
                    st.error(f"Zone validation failed: {exc}")

        st.caption(
            "Zone changes are recorded in the audit log."
        )

    else:
        st.info(
            "Only administrators can create or update zones."
        )


# ==========================================================
# 17. SNAPSHOT GALLERY
# ==========================================================

elif page == "Snapshot Gallery":

    section_title(
        "Captured evidence",
        "Review security snapshots in a consistent, easy-to-scan grid.",
    )

    snapshots = sorted(
        SNAPSHOT_DIR.glob("alert_*.jpg"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )

    if not snapshots:
        st.info(
            "No snapshots found. Snapshots will appear "
            "when the alert pipeline captures an event."
        )
    else:
        st.caption(f"{len(snapshots)} snapshot(s) available.")
        columns_per_row = 3
        columns = st.columns(columns_per_row)

        for index, snapshot in enumerate(snapshots):
            with columns[index % columns_per_row]:
                with st.container(border=True):
                    try:
                        with Image.open(snapshot) as source_image:
                            image = source_image.convert("RGB")
                            square_image = ImageOps.fit(
                                image,
                                (360, 360),
                                method=Image.Resampling.LANCZOS,
                            )

                        st.image(
                            square_image,
                            use_container_width=True,
                        )
                        st.caption(snapshot.name)
                        captured_at = datetime.fromtimestamp(
                            snapshot.stat().st_mtime
                        ).strftime("%d %b %Y · %I:%M:%S %p")
                        st.caption(f"Captured: {captured_at}")
                    except (OSError, ValueError) as exc:
                        st.warning(f"Could not display {snapshot.name}: {exc}")


# ==========================================================
# 18. AUDIT & SECURITY
# ==========================================================

elif page == "Audit & Security":

    section_title(
        "Audit-chain integrity",
        "Verify that recorded security events have not been altered.",
    )

    valid, message = get_audit_status()

    if valid:
        st.success("Audit chain verified successfully.")
    else:
        st.error("Audit integrity verification failed.")

    st.code(message)

    st.divider()

    st.subheader("Audit log")

    if AUDIT_PATH.exists():
        lines = AUDIT_PATH.read_text(
            encoding="utf-8"
        ).splitlines()

        entries = []

        for line in lines:
            try:
                entries.append(json.loads(line))
            except json.JSONDecodeError:
                continue

        if entries:
            st.dataframe(
                pd.DataFrame(entries),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("The audit log is empty.")

    else:
        st.info("No audit log has been created yet.")

    st.divider()

    st.subheader("Storage status")

    storage_items = {
        "Alerts database": DB_PATH,
        "Audit log": AUDIT_PATH,
        "Zone directory": ZONE_DIR,
        "Snapshot directory": SNAPSHOT_DIR,
        "YOLO model": MODEL_PATH,
    }

    for name, path in storage_items.items():
        col1, col2 = st.columns([3, 1])

        col1.write(name)
        col2.write(
            "Available" if path.exists() else "Missing"
        )


# ==========================================================
# 19. FOOTER
# ==========================================================

st.divider()

st.caption(
    "Campus Security Monitoring System | "
    "YOLO • Behavioral Analytics • SQLite • Audit Logging"
)
