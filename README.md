cd /d D:\CampusSecurity\Campus_Intrusion && python -c "from pathlib import Path; Path('README.md').write_text('''# Campus Security — AI-Driven Campus Intrusion Detection System

A modular, security-hardened final-year computer vision and surveillance engineering project built for real-time person tracking, restricted-zone intrusion analysis, alert management, and edge deployment on **NVIDIA Jetson Nano (4GB)**.

---

## Key Features

- **Real-Time Analytics & Behavioral Rules (`src/analytics/`)**:
  - `YOLOv8n` + `ByteTrack` tracking via `CampusIntrusionEngine` with monotonic timing (`time.monotonic()`), bounded trajectory history, and stale-track cleanup.
  - Polygon restricted-zone checks with consecutive-frame confirmation (`intrusion_confirm_frames`) to suppress detector flicker.
  - Loitering detection with grace-period handling for brief track dropouts, pixel-velocity running checks, and overnight curfew wrap-around support.
- **Alert Pipeline & Persistence (`src/alerts/`)**:
  - Cooldown-based alert deduplication, SQLite persistence, jailed snapshot saving, and retention policies.
- **Interactive Zone Drawer & Monitoring UI (`src/ui/`)**:
  - Polygon zone editor with save/load support for campus zones (`storage/zones/*.json`) and monitoring workflows.
- **Security Hardening (`src/security/` & `docs/threat_model.md`)**:
  - STRIDE threat model documentation.
  - SHA-256 artifact integrity verification (`compute_sha256`, `verify_sha256`, `load_manifest`).
  - Input/identifier validation, polygon clamping, and path-traversal-safe snapshot path resolution.
  - Hash-chained, tamper-evident audit logging (`TamperEvidentAuditLog`) with chain verification.

---

## Repository Structure

```text
Campus-Security/
├── docs/
│   └── threat_model.md               # STRIDE threat model and mitigations
├── samples/
│   └── bus.jpg                       # Sample image for static zone inference
├── src/
│   ├── analytics/
│   │   ├── config.py                 # Validated AnalyticsConfig dataclass
│   │   ├── rules.py                  # Spatial/temporal rule evaluation & polygon checks
│   │   └── engine.py                 # YOLOv8n + ByteTrack inference & annotation engine
│   ├── alerts/
│   │   └── pipeline.py               # Cooldown deduplication, DB storage, snapshots
│   ├── security/
│   │   ├── audit_log.py              # Hash-chained audit log & tamper verifier
│   │   ├── integrity.py              # SHA-256 hashing & manifest helpers
│   │   └── validation.py             # Safe path resolution, ID checks, clamping
│   └── ui/
│       ├── app.py                    # Monitoring application entry point
│       ├── components.py             # Reusable UI helpers
│       ├── zone_drawer.py            # Interactive polygon drawer & zone persistence
│       └── styles/theme.css          # UI styling
├── storage/
│   └── zones/                        # Saved zone JSON configs (ServerRoom, etc.)
├── tests/
│   ├── test_rules.py                 # Unit tests for rules & curfew logic
│   ├── test_security.py              # Unit tests for integrity, paths, audit log
│   ├── test_alert_pipeline.py        # Alert pipeline tests
│   └── test_zone_drawer.py           # Zone drawer tests
├── run_member_a_test.py              # Video engine sanity check (data/sample.mp4)
├── run_zone_drawer.py                # Interactive zone drawer on EPFL video
├── run_zone_integration.py           # Zone JSON + engine + audit log check
├── run_zone_inference.py             # End-to-end image inference + DB + audit check
├── run_epfl_video_test.py            # End-to-end video analysis, DB, snapshots, audit
├── .gitignore
└── README.md
