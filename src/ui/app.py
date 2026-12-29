
from __future__ import annotations

import json
import hmac
import os
from pathlib import Path
from datetime import datetime, timezone

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from src.analytics.config import AnalyticsConfig
from src.analytics.engine import CampusIntrusionEngine
from src.alerts.pipeline import AlertPipeline
from src.security.audit_log import TamperEvidentAuditLog
from src.security.validation import validate_identifier
from src.analytics.rules import validate_and_build_polygon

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

st.set_page_config(
    page_title="Campus Security",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

load_custom_css()

for directory in (
    STORAGE_DIR,
    ZONE_DIR,
    SNAPSHOT_DIR,
    OUTPUT_DIR,
):
    directory.mkdir(parents=True, exist_ok=True)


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
            account["username"]
        )

        password_matches = hmac.compare_digest(
            password,
            account["password"]
        )

        if username_matches and password_matches:
            return role

    return None


def logout():

    for key in DEFAULT_STATE:
        if key in st.session_state:
            del st.session_state[key]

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
        unsafe_allow_html=True
    )

    with st.container(border=True):

        st.subheader("Welcome back")
        st.caption("Sign in to access the security dashboard.")

        username = st.text_input(
            "Username",
            placeholder="Enter username"
        )

        password = st.text_input(
            "Password",
            type="password",
            placeholder="Enter password"
        )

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
            "Authentication is not configured. Create "
            ".streamlit/secrets.toml before signing in."
        )


if not st.session_state.authenticated:
    login_page()
    st.stop()


# ==========================================================
# 4. BACKEND INITIALIZATION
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

    return AlertPipeline(
        db_path=DB_PATH,
        snapshot_dir=SNAPSHOT_DIR,
        cooldown_seconds=10.0,
        audit_log=audit_log,
    )


def get_audit_status():

    audit_log = TamperEvidentAuditLog(AUDIT_PATH)

    return audit_log.verify()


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

        except (OSError, ValueError, KeyError, TypeError):
            continue

    return zones


def get_alert_data(limit=100):

    pipeline = get_alert_pipeline()

    rows = pipeline.get_alerts(limit=limit)

    return [dict(row) for row in rows]


def load_zone_for_frame(engine, frame):

    height, width = frame.shape[:2]

    zones = get_all_zones()

    if not zones:

        engine.set_zone(
            [],
            zone_name="No active zone"
        )

        return None

    matching = [
        zone for zone in zones
        if (
            zone["frame_width"] == width
            and zone["frame_height"] == height
        )
    ]

    if not matching:

        engine.set_zone(
            [],
            zone_name="No active zone"
        )

        return None

    # Use the most recently modified compatible zone.
    selected = max(
        matching,
        key=lambda zone: zone["file"].stat().st_mtime
    )

    points = [
        (float(x), float(y))
        for x, y in selected["points"]
    ]

    engine.set_zone(
        points,
        zone_name=selected["zone_name"]
    )

    return selected["zone_name"]


def process_uploaded_image(uploaded_file):

    image = Image.open(uploaded_file).convert("RGB")

    frame = cv2.cvtColor(
        np.array(image),
        cv2.COLOR_RGB2BGR
    )

    engine = get_engine()

    active_zone = load_zone_for_frame(
        engine,
        frame
    )

    annotated, events = engine.process_frame(frame)

    pipeline = get_alert_pipeline()

    new_alerts = pipeline.process_events(
        events,
        frame=frame,
        actor=st.session_state.username
    )

    output_path = OUTPUT_DIR / (
        "dashboard_" +
        datetime.now().strftime("%Y%m%d_%H%M%S") +
        ".jpg"
    )

    cv2.imwrite(
        str(output_path),
        annotated
    )

    st.session_state.last_inference = datetime.now()
    st.session_state.last_output = str(output_path)
    st.session_state.last_events = events

    return (
        annotated,
        events,
        new_alerts,
        active_zone
    )


# ==========================================================
# 5. SIDEBAR NAVIGATION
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
        unsafe_allow_html=True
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

    role_label = st.session_state.role.upper()

    status_badge(
        role_label,
        True
    )

    st.divider()

    if st.button(
        "Sign out",
        use_container_width=True
    ):
        logout()

    st.caption("Campus Security System · v1.0")


# ==========================================================
# 6. HEADER
# ==========================================================

page = st.session_state.page

header_titles = {
    "Overview": (
        "Overview",
        "Monitor your campus security operations."
    ),
    "Live Monitoring": (
        "Live Monitoring",
        "Run detection and inspect camera imagery."
    ),
    "Alert Management": (
        "Alert Management",
        "Review and investigate security events."
    ),
    "Zone Configuration": (
        "Zone Configuration",
        "Manage saved restricted security zones."
    ),
    "Snapshot Gallery": (
        "Snapshot Gallery",
        "Review captured security evidence."
    ),
    "Audit & Security": (
        "Audit & Security",
        "Monitor audit integrity and security activity."
    ),
}

title, subtitle = header_titles[page]

page_header(title, subtitle)

st.divider()


# ==========================================================
# 7. OVERVIEW PAGE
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

        intrusion_count = sum(
            row.get("alert_type") == "INTRUSION"
            for row in today_alerts
        )

        loitering_count = sum(
            row.get("alert_type") == "LOITERING"
            for row in today_alerts
        )

        c1, c2, c3, c4 = st.columns(4)

        with c1:
            metric_card(
                "Total alerts",
                total_alerts,
                "All recorded database alerts"
            )

        with c2:
            metric_card(
                "Today's alerts",
                len(today_alerts),
                "Events recorded today"
            )

        with c3:
            metric_card(
                "Restricted zones",
                len(zones),
                "Saved zone configurations"
            )

        with c4:
            metric_card(
                "Intrusions today",
                intrusion_count,
                "Confirmed intrusion events"
            )

        st.write("")

        left, right = st.columns(
            [1.65, 1],
            gap="large"
        )

        with left:

            with st.container(border=True):

                section_title(
                    "Recent security events",
                    "Latest events from the alert database."
                )

                if alerts:

                    df = pd.DataFrame(alerts[:10])

                    display_columns = [
                        col for col in [
                            "id",
                            "timestamp_utc",
                            "alert_type",
                            "track_id",
                            "zone_name",
                            "speed_px_s",
                        ]
                        if col in df.columns
                    ]

                    st.dataframe(
                        df[display_columns],
                        use_container_width=True,
                        hide_index=True,
                    )

                else:
                    st.info("No security alerts recorded yet.")

        with right:

            with st.container(border=True):

                section_title(
                    "System health",
                    "Backend integrity checks."
                )

                status_badge(
                    "AUDIT VERIFIED" if audit_valid
                    else "AUDIT COMPROMISED",
                    audit_valid
                )

                st.write("")

                st.write(
                    "Audit chain: ",
                    "Verified" if audit_valid else "Failed"
                )

                st.write(
                    "Alert database: ",
                    "Available" if DB_PATH.exists() else "Not initialized"
                )

                st.write(
                    "YOLO model: ",
                    "Available" if MODEL_PATH.exists() else "Missing"
                )

                st.write(
                    "Saved zones: ",
                    len(zones)
                )

                st.caption(audit_message)

        st.write("")

        with st.container(border=True):

            section_title(
                "Alert distribution",
                "Recorded alert categories."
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
                st.info(
                    "Alert analytics will appear after "
                    "the first security event."
                )

    except Exception as exc:
        st.error(f"Dashboard initialization failed: {exc}")


# ==========================================================
# 8. LIVE MONITORING PAGE
# ==========================================================

elif page == "Live Monitoring":

    st.info(
        "This first dashboard version processes uploaded "
        "images. Continuous CCTV/video streaming will be "
        "integrated as a separate monitoring step."
    )

    with st.container(border=True):

        section_title(
            "Image-based security analysis",
            "Upload a camera image to run YOLO detection."
        )

        uploaded_file = st.file_uploader(
            "Upload camera image",
            type=["jpg", "jpeg", "png"],
            key="monitor_upload"
        )

        if uploaded_file:

            preview = Image.open(
                uploaded_file
            ).convert("RGB")

            st.image(
                preview,
                caption="Original camera image",
                use_container_width=True
            )

            if st.button(
                "Run security detection",
                type="primary",
                use_container_width=True
            ):

                try:

                    with st.spinner(
                        "Running YOLO inference..."
                    ):

                        uploaded_file.seek(0)

                        annotated, events, new_alerts, zone = (
                            process_uploaded_image(uploaded_file)
                        )

                    st.success("Inference completed.")

                    st.write(
                        f"Active zone: {zone or 'None'}"
                    )

                    st.image(
                        cv2.cvtColor(
                            annotated,
                            cv2.COLOR_BGR2RGB
                        ),
                        caption="YOLO annotated output",
                        use_container_width=True
                    )

                    c1, c2 = st.columns(2)

                    c1.metric(
                        "Detected events",
                        len(events)
                    )

                    c2.metric(
                        "New alerts stored",
                        len(new_alerts)
                    )

                    if events:
                        st.dataframe(
                            pd.DataFrame(events),
                            use_container_width=True,
                            hide_index=True
                        )
                    else:
                        st.info(
                            "No behavioral alerts were generated "
                            "for this image."
                        )

                except Exception as exc:
                    st.error(
                        f"Inference failed: {exc}"
                    )

    if st.session_state.last_output:

        st.caption(
            "Last inference output: " +
            st.session_state.last_output
        )


# ==========================================================
# 9. ALERT MANAGEMENT PAGE
# ==========================================================

elif page == "Alert Management":

    try:

        alerts = get_alert_data(500)

        if not alerts:

            st.info(
                "No alerts available. Run an inference "
                "to populate the alert database."
            )

        else:

            df = pd.DataFrame(alerts)

            filter_col, search_col = st.columns(2)

            with filter_col:

                alert_types = sorted(
                    df["alert_type"].dropna().unique().tolist()
                )

                selected_type = st.selectbox(
                    "Filter by alert type",
                    ["All"] + alert_types
                )

            with search_col:

                search = st.text_input(
                    "Search zone or track ID"
                )

            filtered = df.copy()

            if selected_type != "All":

                filtered = filtered[
                    filtered["alert_type"] == selected_type
                ]

            if search:

                filtered = filtered[
                    filtered.astype(str)
                    .apply(
                        lambda col: col.str.contains(
                            search,
                            case=False,
                            na=False
                        )
                    )
                    .any(axis=1)
                ]

            st.metric(
                "Matching alerts",
                len(filtered)
            )

            st.dataframe(
                filtered,
                use_container_width=True,
                hide_index=True
            )

            st.divider()

            section_title(
                "Alert evidence",
                "Inspect snapshots associated with recorded alerts."
            )

            if "snapshot_path" in filtered.columns:

                for _, row in filtered.iterrows():

                    snapshot = row.get("snapshot_path")

                    if not snapshot:
                        continue

                    snapshot_path = Path(str(snapshot))

                    if not snapshot_path.is_absolute():
                        snapshot_path = ROOT_DIR / snapshot_path

                    if snapshot_path.exists():

                        with st.expander(
                            f"Alert #{row.get('id')} — "
                            f"{row.get('alert_type')}"
                        ):

                            st.image(
                                str(snapshot_path),
                                use_container_width=True
                            )

    except Exception as exc:
        st.error(f"Unable to load alerts: {exc}")


# ==========================================================
# 10. ZONE CONFIGURATION PAGE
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
            zone_names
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
            "Enter polygon coordinates in source-frame pixels."
        )

        with st.form("zone_form"):

            zone_name = st.text_input(
                "Zone name",
                placeholder="ServerRoom"
            )

            frame_width = st.number_input(
                "Frame width",
                min_value=1,
                value=810
            )

            frame_height = st.number_input(
                "Frame height",
                min_value=1,
                value=1080
            )

            default_points = json.dumps(
                [
                    [100, 100],
                    [700, 100],
                    [700, 700],
                    [100, 700],
                ],
                indent=2
            )

            points_text = st.text_area(
                "Polygon vertices (JSON)",
                value=default_points,
                height=180
            )

            submitted = st.form_submit_button(
                "Validate and save zone",
                use_container_width=True
            )

            if submitted:

                try:

                    safe_name = validate_identifier(
                        zone_name,
                        "zone_name"
                    )

                    raw_points = json.loads(points_text)

                    points = [
                        (float(point[0]), float(point[1]))
                        for point in raw_points
                    ]

                    if any(len(point) != 2 for point in raw_points):
                        raise ValueError(
                            "Every vertex must contain exactly two coordinates."
                        )

                    from src.security.validation import (
                        clamp_polygon_to_frame,
                        resolve_safe_snapshot_path,
                    )

                    clamped = clamp_polygon_to_frame(
                        points,
                        width=int(frame_width),
                        height=int(frame_height)
                    )

                    validate_and_build_polygon(clamped)

                    target = resolve_safe_snapshot_path(
                        ZONE_DIR,
                        f"zone_{safe_name}.json"
                    )

                    payload = {
                        "zone_name": safe_name,
                        "frame_width": int(frame_width),
                        "frame_height": int(frame_height),
                        "points": clamped,
                    }

                    # Persist validated configuration.
                    target.write_text(
                        json.dumps(payload, indent=2),
                        encoding="utf-8"
                    )

                    # Append an audit record.
                    audit_log = TamperEvidentAuditLog(AUDIT_PATH)

                    audit_log.append(
                        actor=st.session_state.username,
                        action="ZONE_SAVED",
                        details={
                            "zone_name": safe_name,
                            "file": target.name,
                            "vertex_count": len(clamped),
                        }
                    )

                    st.success(
                        f"Zone '{safe_name}' saved successfully."
                    )

                    st.rerun()

                except (
                    ValueError,
                    TypeError,
                    KeyError,
                    IndexError,
                    json.JSONDecodeError,
                ) as exc:

                    st.error(
                        f"Zone validation failed: {exc}"
                    )

    else:

        st.info(
            "Only administrators can create or update zones."
        )


# ==========================================================
# 11. SNAPSHOT GALLERY
# ==========================================================

elif page == "Snapshot Gallery":

    section_title(
        "Captured evidence",
        "Browse available security snapshots."
    )

    snapshots = sorted(
        SNAPSHOT_DIR.glob("*"),
        key=lambda path: path.stat().st_mtime,
        reverse=True
    )

    snapshots = [
        path for path in snapshots
        if path.suffix.lower() in (
            ".jpg", ".jpeg", ".png"
        )
    ]

    if not snapshots:

        st.info(
            "No snapshots found. Snapshots will appear "
            "when the alert pipeline captures an event."
        )

    else:

        st.caption(
            f"{len(snapshots)} snapshot(s) available."
        )

        columns = st.columns(3)

        for index, snapshot in enumerate(snapshots):

            with columns[index % 3]:

                with st.container(border=True):

                    st.image(
                        str(snapshot),
                        use_container_width=True
                    )

                    st.caption(snapshot.name)

                    st.caption(
                        datetime.fromtimestamp(
                            snapshot.stat().st_mtime
                        ).strftime("%d %b %Y · %I:%M %p")
                    )


# ==========================================================
# 12. AUDIT & SECURITY
# ==========================================================

elif page == "Audit & Security":

    section_title(
        "Audit-chain integrity",
        "Verify that recorded security events have not been altered."
    )

    valid, message = get_audit_status()

    if valid:

        st.success(
            "Audit chain verified successfully."
        )

    else:

        st.error(
            "Audit integrity verification failed."
        )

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
                hide_index=True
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

        exists = path.exists()

        col1, col2 = st.columns([3, 1])

        col1.write(name)

        col2.write(
            "Available" if exists else "Missing"
        )


# ==========================================================
# 13. FOOTER
# ==========================================================

st.divider()

st.caption(
    "Campus Security Monitoring System | "
    "YOLO • Behavioral Analytics • SQLite • Audit Logging"
)
