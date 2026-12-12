"""Dashboard statistics API."""
from datetime import datetime, timedelta, timezone
from typing import Optional
# pyrefly: ignore [missing-import]
from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session
from sqlalchemy import func

from app.database.session import get_db
from app.database.models import (
    User, Device, Evidence, BlockchainRecord,
    EvidenceStatusEnum, DeviceStatusEnum, BlockchainStatusEnum, RoleEnum
)
from app.schemas.schemas import DashboardStats
from app.security.rbac import (
    require_admin_or_above,
    require_any_authenticated,
    get_current_user_optional,
    is_admin_or_above,
)

IST_TZ = timezone(timedelta(hours=5, minutes=30))


def _to_ist(dt: Optional[datetime]) -> Optional[datetime]:
    if dt is None:
        return None
    aware = dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)
    return aware.astimezone(IST_TZ)


def _to_utc_iso(dt: Optional[datetime]) -> Optional[str]:
    if dt is None:
        return None
    aware = dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)
    return aware.isoformat()

router = APIRouter(prefix="/api/dashboard", tags=["Dashboard"])


@router.get("/statistics", response_model=DashboardStats)
async def get_statistics(
    current_user: User = Depends(require_admin_or_above),
    db: Session = Depends(get_db),
):
    today = datetime.utcnow().date()
    today_ist = datetime.now(IST_TZ).date()
    week_ago = datetime.utcnow() - timedelta(days=7)

    ev_q = db.query(Evidence).filter(Evidence.deleted_at == None)

    # ─── Aggregate Today's Poultry Metrics (IST calendar day across all officers) ───
    today_eggs = 0
    today_trays = 0
    today_missing = 0
    today_hens = 0
    try:
        from app.database.models import EggCountSession, HenCountSession
        since_utc = datetime.now(IST_TZ).replace(hour=0, minute=0, second=0, microsecond=0).astimezone(timezone.utc) - timedelta(hours=12)
        egg_candidates = db.query(EggCountSession).filter(EggCountSession.created_at >= since_utc.replace(tzinfo=None)).all()
        egg_sessions_today = [s for s in egg_candidates if _to_ist(s.created_at) and _to_ist(s.created_at).date() == today_ist]
        today_eggs = sum((s.egg_count or 0) for s in egg_sessions_today)
        today_trays = sum((s.tray_count or 0) for s in egg_sessions_today)
        today_missing = sum((s.missing_egg_count or 0) for s in egg_sessions_today)

        hen_candidates = db.query(HenCountSession).filter(HenCountSession.created_at >= since_utc.replace(tzinfo=None)).all()
        hen_sessions_today = [s for s in hen_candidates if _to_ist(s.created_at) and _to_ist(s.created_at).date() == today_ist]
        today_hens = sum((s.total_count or 0) for s in hen_sessions_today)
    except Exception as e:
        print(f"[Dashboard Note] Poultry stats error: {e}")

    return DashboardStats(
        total_evidence=ev_q.count(),
        verified_evidence=ev_q.filter(Evidence.status == EvidenceStatusEnum.VERIFIED).count(),
        suspicious_evidence=ev_q.filter(Evidence.status == EvidenceStatusEnum.SUSPICIOUS).count(),
        pending_sync=ev_q.filter(Evidence.status == EvidenceStatusEnum.PENDING_SYNC).count(),
        active_users=db.query(User).filter(User.is_active == True, User.deleted_at == None).count(),
        registered_devices=db.query(Device).count(),
        authorized_devices=db.query(Device).filter(Device.status == DeviceStatusEnum.AUTHORIZED).count(),
        blockchain_records=db.query(BlockchainRecord).filter(
            BlockchainRecord.status == BlockchainStatusEnum.REGISTERED
        ).count(),
        evidence_today=ev_q.filter(func.date(Evidence.created_at) == today).count(),
        evidence_this_week=ev_q.filter(Evidence.created_at >= week_ago).count(),
        today_eggs=today_eggs,
        today_trays=today_trays,
        today_missing_eggs=today_missing,
        today_hens=today_hens,
    )


@router.get("/evidence-trend")
async def get_evidence_trend(
    days: int = 30,
    current_user: User = Depends(require_admin_or_above),
    db: Session = Depends(get_db),
):
    """Return daily evidence counts for the last N days."""
    since = datetime.utcnow() - timedelta(days=days)
    rows = (
        db.query(func.date(Evidence.created_at).label("date"), func.count().label("count"))
        .filter(Evidence.created_at >= since, Evidence.deleted_at == None)
        .group_by(func.date(Evidence.created_at))
        .order_by(func.date(Evidence.created_at))
        .all()
    )
    return [{"date": str(r.date), "count": r.count} for r in rows]


@router.get("/status-distribution")
async def get_status_distribution(
    current_user: User = Depends(require_admin_or_above),
    db: Session = Depends(get_db),
):
    """Return evidence count by status."""
    rows = (
        db.query(Evidence.status, func.count().label("count"))
        .filter(Evidence.deleted_at == None)
        .group_by(Evidence.status)
        .all()
    )
    return [{"status": r.status.value, "count": r.count} for r in rows]


@router.get("/department-stats")
async def get_department_stats(
    current_user: User = Depends(require_admin_or_above),
    db: Session = Depends(get_db),
):
    """Return evidence count per department."""
    from app.database.models import Department
    rows = (
        db.query(Department.name, Department.code, func.count(Evidence.id).label("count"))
        .join(User, User.department_id == Department.id, isouter=True)
        .join(Evidence, Evidence.user_id == User.id, isouter=True)
        .filter(Evidence.deleted_at == None)
        .group_by(Department.id, Department.name, Department.code)
        .all()
    )
    return [{"name": r.name, "code": r.code, "evidence_count": r.count} for r in rows]


@router.get("/daily-hen-summary")
async def get_daily_hen_summary(
    user_id: Optional[str] = Query(None),
    current_user: Optional[User] = Depends(get_current_user_optional),
    db: Session = Depends(get_db),
):
    """Return daily total hen counts grouped by IST date (Admins see all field officers)."""
    from app.database.models import HenCountSession
    q = db.query(HenCountSession)
    if current_user and not is_admin_or_above(current_user):
        q = q.filter(HenCountSession.user_id == current_user.id)
    elif user_id:
        q = q.filter(HenCountSession.user_id == user_id)
    sessions = q.order_by(HenCountSession.created_at.desc()).all()
    day_map = {}
    for s in sessions:
        ist_dt = _to_ist(s.created_at)
        date_str = ist_dt.strftime("%Y-%m-%d")
        formatted = ist_dt.strftime("%d %b %Y")
        if date_str not in day_map:
            day_map[date_str] = {
                "date": date_str,
                "formatted_date": formatted,
                "total_hens": 0,
                "sessions_count": 0,
                "peak_visible": 0
            }
        day_map[date_str]["total_hens"] += (s.total_count or 0)
        day_map[date_str]["sessions_count"] += 1
        day_map[date_str]["peak_visible"] = max(day_map[date_str]["peak_visible"], s.visible_count or 0)
    return list(day_map.values())


@router.get("/daily-egg-summary")
async def get_daily_egg_summary(
    user_id: Optional[str] = Query(None),
    current_user: Optional[User] = Depends(get_current_user_optional),
    db: Session = Depends(get_db),
):
    """Return daily total egg and tray counts grouped by IST date with deductions, timestamps, and officer."""
    from app.database.models import EggCountSession
    q = db.query(EggCountSession)
    if current_user and not is_admin_or_above(current_user):
        q = q.filter(EggCountSession.user_id == current_user.id)
    elif user_id:
        q = q.filter(EggCountSession.user_id == user_id)
    sessions = q.order_by(EggCountSession.created_at.desc()).all()
    day_map = {}
    for s in sessions:
        ist_dt = _to_ist(s.created_at)
        date_str = ist_dt.strftime("%Y-%m-%d")
        formatted = ist_dt.strftime("%d %b %Y")
        if date_str not in day_map:
            day_map[date_str] = {
                "date": date_str,
                "formatted_date": formatted,
                "total_eggs": 0,
                "total_trays": 0,
                "expected_eggs": 0,
                "missing_eggs": 0,
                "sessions_count": 0,
                "recent_sessions": []
            }
        day_map[date_str]["total_eggs"] += (s.egg_count or 0)
        day_map[date_str]["total_trays"] += (s.tray_count or 0)
        day_map[date_str]["expected_eggs"] += (s.expected_egg_count or 0)
        day_map[date_str]["missing_eggs"] += (s.missing_egg_count or 0)
        day_map[date_str]["sessions_count"] += 1
        if len(day_map[date_str]["recent_sessions"]) < 10:
            day_map[date_str]["recent_sessions"].append({
                "id": s.id,
                "time": ist_dt.strftime("%I:%M:%S %p"),
                "tray_count": s.tray_count,
                "egg_count": s.egg_count,
                "missing_egg_count": s.missing_egg_count,
                "detection_mode": s.detection_mode,
                "source_type": s.source_type,
                "confidence": s.confidence,
                "user_id": s.user_id,
                "user_name": s.user_name,
                "user_email": s.user_email,
                "user_role": s.user_role,
                "notes": s.notes,
            })
    return list(day_map.values())


@router.get("/poultry-overview")
async def get_poultry_overview(
    current_user: Optional[User] = Depends(get_current_user_optional),
    db: Session = Depends(get_db),
):
    """Consolidated poultry overview for Main Dashboard (all field officers for Admin/Super Admin)."""
    from app.database.models import EggCountSession, HenCountSession
    today_ist = datetime.now(IST_TZ).date()
    today_str = today_ist.strftime("%Y-%m-%d")

    egg_q = db.query(EggCountSession)
    hen_q = db.query(HenCountSession)
    if current_user and not is_admin_or_above(current_user):
        egg_q = egg_q.filter(EggCountSession.user_id == current_user.id)
        hen_q = hen_q.filter(HenCountSession.user_id == current_user.id)

    egg_sessions = egg_q.order_by(EggCountSession.created_at.desc()).all()
    hen_sessions = hen_q.order_by(HenCountSession.created_at.desc()).all()

    today_egg_sessions = [s for s in egg_sessions if _to_ist(s.created_at).strftime("%Y-%m-%d") == today_str]
    today_hen_sessions = [s for s in hen_sessions if _to_ist(s.created_at).strftime("%Y-%m-%d") == today_str]

    return {
        "today": {
            "date": today_ist.strftime("%d %b %Y"),
            "eggs": sum((s.egg_count or 0) for s in today_egg_sessions),
            "trays": sum((s.tray_count or 0) for s in today_egg_sessions),
            "missing_eggs": sum((s.missing_egg_count or 0) for s in today_egg_sessions),
            "egg_sessions": len(today_egg_sessions),
            "hens": sum((s.total_count or 0) for s in today_hen_sessions),
            "hen_sessions": len(today_hen_sessions),
        },
        "all_time": {
            "eggs": sum((s.egg_count or 0) for s in egg_sessions),
            "trays": sum((s.tray_count or 0) for s in egg_sessions),
            "missing_eggs": sum((s.missing_egg_count or 0) for s in egg_sessions),
            "hens": sum((s.total_count or 0) for s in hen_sessions),
        }
    }


@router.get("/field-officer-summary")
async def get_field_officer_summary(
    limit: int = Query(50, ge=1, le=200),
    current_user: User = Depends(require_any_authenticated),
    db: Session = Depends(get_db),
):
    """Per-Field-Officer egg & hen count breakdown + recent activity feed for Admin & Super Admin."""
    from app.database.models import EggCountSession, HenCountSession

    admin_view = is_admin_or_above(current_user)
    today_str = datetime.now(IST_TZ).strftime("%Y-%m-%d")

    egg_q = db.query(EggCountSession)
    hen_q = db.query(HenCountSession)
    if not admin_view:
        egg_q = egg_q.filter(EggCountSession.user_id == current_user.id)
        hen_q = hen_q.filter(HenCountSession.user_id == current_user.id)

    egg_sessions = egg_q.order_by(EggCountSession.created_at.desc()).all()
    hen_sessions = hen_q.order_by(HenCountSession.created_at.desc()).all()

    officers_map: dict[str, dict] = {}

    def _ensure_officer(uid: Optional[str], name: Optional[str], email: Optional[str], role: Optional[str], is_active: bool = True):
        key = uid or "__unassigned__"
        if key not in officers_map:
            officers_map[key] = {
                "user_id": uid,
                "full_name": name or ("Unassigned / Legacy" if uid is None else "Officer"),
                "email": email or "",
                "role": role or ("LEGACY" if uid is None else "FIELD_OFFICER"),
                "is_active": is_active,
                "today_eggs": 0,
                "today_trays": 0,
                "today_missing_eggs": 0,
                "today_egg_sessions": 0,
                "today_hens": 0,
                "today_hen_sessions": 0,
                "total_eggs": 0,
                "total_trays": 0,
                "total_missing_eggs": 0,
                "total_egg_sessions": 0,
                "total_hens": 0,
                "total_hen_sessions": 0,
                "last_activity_at": None,
            }
        return officers_map[key]

    if admin_view:
        officer_users = (
            db.query(User)
            .filter(User.deleted_at == None, User.role == RoleEnum.FIELD_OFFICER)
            .order_by(User.full_name.asc())
            .all()
        )
        for u in officer_users:
            _ensure_officer(u.id, u.full_name or u.username, u.email, u.role.value, u.is_active)
    else:
        _ensure_officer(
            current_user.id,
            current_user.full_name or current_user.username,
            current_user.email,
            current_user.role.value,
            current_user.is_active,
        )

    recent_activity = []

    for s in egg_sessions:
        ist_dt = _to_ist(s.created_at)
        is_today = ist_dt is not None and ist_dt.strftime("%Y-%m-%d") == today_str
        iso_ts = _to_utc_iso(s.created_at)
        entry = _ensure_officer(s.user_id, s.user_name, s.user_email, s.user_role)
        entry["total_eggs"] += (s.egg_count or 0)
        entry["total_trays"] += (s.tray_count or 0)
        entry["total_missing_eggs"] += (s.missing_egg_count or 0)
        entry["total_egg_sessions"] += 1
        if is_today:
            entry["today_eggs"] += (s.egg_count or 0)
            entry["today_trays"] += (s.tray_count or 0)
            entry["today_missing_eggs"] += (s.missing_egg_count or 0)
            entry["today_egg_sessions"] += 1
        if iso_ts and (entry["last_activity_at"] is None or iso_ts > entry["last_activity_at"]):
            entry["last_activity_at"] = iso_ts

        recent_activity.append({
            "id": s.id,
            "kind": "EGG",
            "created_at": iso_ts,
            "user_id": s.user_id,
            "user_name": entry["full_name"],
            "user_email": entry["email"],
            "user_role": entry["role"],
            "egg_count": s.egg_count or 0,
            "tray_count": s.tray_count or 0,
            "expected_egg_count": s.expected_egg_count or 0,
            "missing_egg_count": s.missing_egg_count or 0,
            "hen_count": 0,
            "visible_count": 0,
            "video_duration": 0.0,
            "source_type": s.source_type,
            "detection_mode": s.detection_mode,
            "location_name": s.location_name,
            "saved_image_url": s.saved_image_url,
            "filename": s.image_filename,
            "notes": s.notes,
        })

    for s in hen_sessions:
        ist_dt = _to_ist(s.created_at)
        is_today = ist_dt is not None and ist_dt.strftime("%Y-%m-%d") == today_str
        iso_ts = _to_utc_iso(s.created_at)
        entry = _ensure_officer(s.user_id, s.user_name, s.user_email, s.user_role)
        entry["total_hens"] += (s.total_count or 0)
        entry["total_hen_sessions"] += 1
        if is_today:
            entry["today_hens"] += (s.total_count or 0)
            entry["today_hen_sessions"] += 1
        if iso_ts and (entry["last_activity_at"] is None or iso_ts > entry["last_activity_at"]):
            entry["last_activity_at"] = iso_ts

        recent_activity.append({
            "id": s.id,
            "kind": "HEN",
            "created_at": iso_ts,
            "user_id": s.user_id,
            "user_name": entry["full_name"],
            "user_email": entry["email"],
            "user_role": entry["role"],
            "egg_count": 0,
            "tray_count": 0,
            "expected_egg_count": 0,
            "missing_egg_count": 0,
            "hen_count": s.total_count or 0,
            "visible_count": s.visible_count or 0,
            "video_duration": s.video_duration or 0.0,
            "source_type": s.source_type,
            "detection_mode": "comb_tracker",
            "location_name": None,
            "saved_image_url": None,
            "filename": s.video_filename,
            "notes": s.notes,
        })

    recent_activity.sort(key=lambda x: x["created_at"] or "", reverse=True)
    officers_list = sorted(
        officers_map.values(),
        key=lambda o: (
            o["user_id"] is None,
            -(o["today_eggs"] + o["today_hens"]),
            -(o["total_eggs"] + o["total_hens"]),
            (o["full_name"] or "").lower(),
        ),
    )

    return {
        "is_admin_view": admin_view,
        "today_date": datetime.now(IST_TZ).strftime("%d %b %Y"),
        "officers": officers_list,
        "recent_activity": recent_activity[:limit],
    }

