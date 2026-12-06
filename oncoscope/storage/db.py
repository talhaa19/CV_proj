"""SQLite persistence (SQLAlchemy ORM) for the OncoScope backend.

Large medical volumes live on the filesystem under a configurable storage
root (see `storage_root()`); the database holds only metadata, status and
pointers to files. Configurable via ONCOSCOPE_DB_PATH / ONCOSCOPE_STORAGE_ROOT
env vars so tests and the real app don't share state.
"""
from __future__ import annotations

import os
import uuid
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import (
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    create_engine,
)
from sqlalchemy.orm import DeclarativeBase, Session, relationship, sessionmaker

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def db_path() -> Path:
    override = os.environ.get("ONCOSCOPE_DB_PATH")
    if override:
        return Path(override)
    return PROJECT_ROOT / "data" / "app_storage" / "oncoscope.db"


def storage_root() -> Path:
    override = os.environ.get("ONCOSCOPE_STORAGE_ROOT")
    root = Path(override) if override else PROJECT_ROOT / "data" / "app_storage"
    root.mkdir(parents=True, exist_ok=True)
    return root


class Base(DeclarativeBase):
    pass


def _uuid() -> str:
    return str(uuid.uuid4())


def _now() -> datetime:
    return datetime.now(timezone.utc)


class Study(Base):
    __tablename__ = "studies"
    id = Column(String, primary_key=True, default=_uuid)
    name = Column(String, nullable=False)
    created_at = Column(DateTime, default=_now)
    status = Column(String, default="created")  # created, validated, invalid
    # Directive (2026-12-05, "PREPARE FINAL DELIVERY"): explicit study-level pipeline selection,
    # to eliminate the ambiguity /validate otherwise has to infer (a study using only "FLAIR" ties
    # between the legacy and AdaMM modality-name conventions, since that name is valid in both --
    # see oncoscope/api/main.py::validate_study). Nullable/additive: existing studies created before
    # this column existed have pipeline=None and keep using the inference heuristic unchanged.
    pipeline = Column(String, nullable=True)  # "legacy" | "adamm" | None (infer)

    files = relationship("StudyFile", back_populates="study", cascade="all, delete-orphan")
    jobs = relationship("InferenceJob", back_populates="study", cascade="all, delete-orphan")


class StudyFile(Base):
    __tablename__ = "study_files"
    id = Column(String, primary_key=True, default=_uuid)
    study_id = Column(String, ForeignKey("studies.id"), nullable=False)
    modality = Column(String, nullable=False)  # FLAIR, T1w, T1gd, T2w, or "4D"
    relative_path = Column(String, nullable=False)  # relative to storage_root()
    sha256 = Column(String, nullable=True)
    uploaded_at = Column(DateTime, default=_now)

    study = relationship("Study", back_populates="files")


class InferenceJob(Base):
    __tablename__ = "inference_jobs"
    id = Column(String, primary_key=True, default=_uuid)
    study_id = Column(String, ForeignKey("studies.id"), nullable=False)
    mode = Column(String, nullable=False)  # baseline, improved, comparative
    status = Column(String, default="queued")  # queued, running, completed, failed, cancelled
    progress = Column(Float, default=0.0)
    error_detail = Column(Text, nullable=True)
    created_at = Column(DateTime, default=_now)
    completed_at = Column(DateTime, nullable=True)

    study = relationship("Study", back_populates="jobs")
    result = relationship("InferenceResultRow", back_populates="job", uselist=False, cascade="all, delete-orphan")


class InferenceResultRow(Base):
    __tablename__ = "inference_results"
    id = Column(String, primary_key=True, default=_uuid)
    job_id = Column(String, ForeignKey("inference_jobs.id"), nullable=False, unique=True)
    mask_relative_path = Column(String, nullable=False)
    # Audit-correction (M2-C, confirmed finding #11): mode="comparative" previously ran a real
    # baseline inference but only summarized it into comparison_json, discarding its actual mask --
    # the frontend would have had to rerun baseline inference itself just to show a side-by-side
    # slice/overlay/mesh. Nullable: populated only for comparative jobs, mirrors mask_relative_path.
    baseline_mask_relative_path = Column(String, nullable=True)
    latency_seconds = Column(Float, nullable=True)
    peak_rss_mb = Column(Float, nullable=True)
    device = Column(String, nullable=True)
    missing_modalities = Column(String, nullable=True)  # comma-separated
    tc_voxels = Column(Integer, nullable=True)
    wt_voxels = Column(Integer, nullable=True)
    et_voxels = Column(Integer, nullable=True)
    # AdaMM (primary methodology, 2026-12-05 research realignment) uses a disjoint NET/ED/ET
    # region convention, not the legacy overlapping TC/WT/ET -- additive columns, nullable, so
    # existing legacy rows/queries are unaffected. model_variant disambiguates which convention
    # a given row's region columns follow.
    net_voxels = Column(Integer, nullable=True)
    ed_voxels = Column(Integer, nullable=True)
    model_variant = Column(String, nullable=True, default="legacy")  # "legacy" | "adamm"
    affine_json = Column(Text, nullable=True)
    comparison_json = Column(Text, nullable=True)  # mode="comparative" only: baseline-vs-improved voxel/Dice summary; null otherwise
    # Validation-calibrated spatial refinement (2026-12-06), AdaMM rows only: a second mask derived
    # from mask_relative_path by oncoscope.postprocessing.spatial_refinement, written next to it on
    # request (POST /api/v1/jobs/{id}/refinement). The original mask is never modified.
    refined_mask_relative_path = Column(String, nullable=True)
    refinement_json = Column(Text, nullable=True)  # provenance: frozen config, hashes, removed volume

    job = relationship("InferenceJob", back_populates="result")


class Lesion(Base):
    __tablename__ = "lesions"
    id = Column(String, primary_key=True, default=_uuid)
    job_id = Column(String, ForeignKey("inference_jobs.id"), nullable=False)
    region = Column(String, nullable=False)  # TC/WT/ET
    component_index = Column(Integer, nullable=False)
    voxel_count = Column(Integer, nullable=False)
    volume_mm3 = Column(Float, nullable=False)
    centroid_x = Column(Float, nullable=False)
    centroid_y = Column(Float, nullable=False)
    centroid_z = Column(Float, nullable=False)
    bbox_min_x = Column(Integer)
    bbox_min_y = Column(Integer)
    bbox_min_z = Column(Integer)
    bbox_max_x = Column(Integer)
    bbox_max_y = Column(Integer)
    bbox_max_z = Column(Integer)


class Experiment(Base):
    __tablename__ = "experiments"
    id = Column(String, primary_key=True, default=_uuid)
    name = Column(String, nullable=False)
    description = Column(Text, nullable=True)
    results_json_path = Column(String, nullable=True)
    created_at = Column(DateTime, default=_now)


class ActivityEvent(Base):
    __tablename__ = "activity_events"
    id = Column(String, primary_key=True, default=_uuid)
    kind = Column(String, nullable=False)
    detail = Column(Text, nullable=True)
    created_at = Column(DateTime, default=_now)


_engine = None
_SessionLocal = None


def _add_missing_columns(engine) -> None:
    """Base.metadata.create_all only creates tables that don't exist yet --
    it never alters an existing one, so a column added to a model after a
    database file already exists would otherwise require deleting that
    file. There's no Alembic (or similar) migration tool in this project
    yet, so this does the one thing actually needed so far -- detect and
    add a genuinely missing column via SQLite's own ADD COLUMN -- rather
    than requiring a hand-run "just delete your local db" step every time
    a column is added. Not a general migration system; extend this (or
    adopt a real tool) if the project needs more than additive columns."""
    from sqlalchemy import inspect as sa_inspect

    inspector = sa_inspect(engine)
    for table in Base.metadata.sorted_tables:
        if table.name not in inspector.get_table_names():
            continue  # brand-new table -- create_all already handles this
        existing_columns = {c["name"] for c in inspector.get_columns(table.name)}
        for column in table.columns:
            if column.name not in existing_columns:
                with engine.connect() as conn:
                    conn.exec_driver_sql(f'ALTER TABLE "{table.name}" ADD COLUMN "{column.name}" {column.type}')
                    conn.commit()


def init_db(db_file: Path | None = None):
    """Idempotent: creates the sqlite file + tables if they don't exist yet,
    and returns a sessionmaker. Call once at app startup; also used directly
    by tests with an isolated path."""
    global _engine, _SessionLocal
    path = db_file or db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    _engine = create_engine(f"sqlite:///{path}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(_engine)
    _add_missing_columns(_engine)
    _SessionLocal = sessionmaker(bind=_engine, expire_on_commit=False)
    return _SessionLocal


def get_session() -> Session:
    if _SessionLocal is None:
        init_db()
    return _SessionLocal()
