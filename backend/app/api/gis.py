"""GIS API — evidence markers for Leaflet map."""
from typing import Optional, List
from datetime import datetime
# pyrefly: ignore [missing-import]
from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.database.session import get_db
from app.database.models import User, Evidence, EvidenceMetadata, AIVerification, BlockchainRecord, EvidenceStatusEnum
from app.schemas.schemas import GISMarkerResponse
from app.security.rbac import get_current_user

router = APIRouter(prefix="/api/gis", tags=["GIS"])


@router.get("/evidence", response_model=List[GISMarkerResponse])
async def get_gis_evidence(
    status: Optional[EvidenceStatusEnum] = Query(None),
    user_id: Optional[str] = Query(None),
    date_from: Optional[datetime] = Query(None),
    date_to: Optional[datetime] = Query(None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Return all evidence records with GPS coordinates for the map."""
    q = (
        db.query(Evidence, EvidenceMetadata, AIVerification, BlockchainRecord, User)
        .join(EvidenceMetadata, EvidenceMetadata.evidence_id == Evidence.id, isouter=True)
        .join(AIVerification, AIVerification.evidence_id == Evidence.id, isouter=True)
        .join(BlockchainRecord, BlockchainRecord.evidence_id == Evidence.id, isouter=True)
        .join(User, User.id == Evidence.user_id)
        .filter(Evidence.deleted_at == None)
        .filter(EvidenceMetadata.latitude != None)
    )

    if status:
        q = q.filter(Evidence.status == status)
    if user_id:
        q = q.filter(Evidence.user_id == user_id)
    if date_from:
        q = q.filter(Evidence.created_at >= date_from)
    if date_to:
        q = q.filter(Evidence.created_at <= date_to)

    results = q.limit(500).all()  # Cap for performance

    markers = []
    for ev, meta, ai, bc, user in results:
        if meta and meta.latitude and meta.longitude:
            markers.append(GISMarkerResponse(
                evidence_id=ev.id,
                evidence_number=ev.evidence_number,
                latitude=meta.latitude,
                longitude=meta.longitude,
                status=ev.status,
                capture_timestamp=meta.capture_timestamp,
                officer_name=user.full_name,
                ai_status=ai.status if ai else None,
                ai_confidence=ai.confidence_score if ai else None,
                blockchain_status=bc.status if bc else None,
                thumbnail_url=ev.thumbnail_url,
            ))

    return markers


@router.get("/locations")
async def get_locations(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Return unique location clusters for the map overview."""
    metas = db.query(EvidenceMetadata).limit(500).all()
    return {
        "count": len(metas),
        "locations": [
            {"lat": m.latitude, "lon": m.longitude, "evidence_id": m.evidence_id}
            for m in metas if m.latitude and m.longitude
        ]
    }


import concurrent.futures
import json
import math
import urllib.request
from starlette.concurrency import run_in_threadpool

_GEOCODE_CACHE: dict = {}

_LANDMARK_KEYS = {
    "amenity", "healthcare", "shop", "building", "tourism", "historic",
    "leisure", "place_of_worship", "office", "craft", "railway", "aeroway",
}


def _haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2.0 * r * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))


def _fetch_nominatim(lat: float, lng: float) -> dict:
    url = f"https://nominatim.openstreetmap.org/reverse?format=json&lat={lat}&lon={lng}&zoom=18&addressdetails=1"
    req = urllib.request.Request(url, headers={
        "User-Agent": "GioTag-Poultry-Evidence/1.0 (contact@giotag.gov)",
        "Accept-Language": "en",
    })
    with urllib.request.urlopen(req, timeout=5) as response:
        if response.status == 200:
            return json.loads(response.read().decode("utf-8"))
    return {}


def _fetch_photon(lat: float, lng: float) -> list:
    url = f"https://photon.komoot.io/reverse?lat={lat}&lon={lng}&limit=8"
    req = urllib.request.Request(url, headers={"User-Agent": "GioTag-Poultry/1.0"})
    with urllib.request.urlopen(req, timeout=5) as response:
        if response.status == 200:
            data = json.loads(response.read().decode("utf-8"))
            feats = []
            for feat in data.get("features", []):
                coords = feat.get("geometry", {}).get("coordinates") or []
                props = feat.get("properties") or {}
                if len(coords) >= 2:
                    dist = _haversine_m(lat, lng, float(coords[1]), float(coords[0]))
                else:
                    dist = 9999.0
                feats.append((dist, props))
            feats.sort(key=lambda x: x[0])
            return feats
    return []


def _format_district_label(name: str) -> str:
    clean = (name or "").strip()
    if not clean:
        return ""
    return clean if "district" in clean.lower() else f"{clean} District"


def _reverse_geocode_sync(lat: float, lng: float) -> dict:
    nom_data, photon_feats = {}, []
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            f_nom = pool.submit(_fetch_nominatim, lat, lng)
            f_pho = pool.submit(_fetch_photon, lat, lng)
            try:
                nom_data = f_nom.result(timeout=6) or {}
            except Exception:
                nom_data = {}
            try:
                photon_feats = f_pho.result(timeout=6) or []
            except Exception:
                photon_feats = []
    except Exception:
        pass

    addr = nom_data.get("address", {}) if isinstance(nom_data, dict) else {}

    pho_landmark = ""
    pho_road = ""
    pho_village = ""
    pho_hamlet = ""
    pho_postcode = ""
    pho_state = ""

    for dist_m, props in photon_feats:
        key = (props.get("osm_key") or "").lower()
        val = (props.get("osm_value") or "").lower()
        name = (props.get("name") or "").strip()
        if not pho_state and props.get("state"):
            pho_state = props["state"].strip()
        if not pho_postcode and props.get("postcode"):
            pho_postcode = str(props["postcode"]).strip()
        if not pho_road and props.get("street") and dist_m <= 800:
            pho_road = str(props["street"]).strip()
        if not pho_road and key == "highway" and name and dist_m <= 450:
            pho_road = name
        if not pho_hamlet and props.get("district") and dist_m <= 1000:
            pho_hamlet = str(props["district"]).strip()
        if not pho_hamlet and key == "place" and val in {"hamlet", "neighbourhood", "suburb"} and name and dist_m <= 1000:
            pho_hamlet = name
        if not pho_village and props.get("city") and dist_m <= 500:
            pho_village = str(props["city"]).strip()
        if not pho_village and key == "place" and val in {"village", "town"} and name and dist_m <= 1500:
            pho_village = name
        if not pho_landmark and key in _LANDMARK_KEYS and name and dist_m <= 1200:
            pho_landmark = f"Near {name}"

    if addr or photon_feats:
        village = (
            addr.get("village")
            or addr.get("suburb")
            or pho_village
            or addr.get("hamlet")
            or addr.get("neighbourhood")
            or addr.get("residential")
            or pho_hamlet
            or addr.get("town")
            or ""
        )
        hamlet = addr.get("hamlet") or pho_hamlet or ""
        town_city = addr.get("town") or addr.get("city") or addr.get("municipality") or ""
        taluk = addr.get("county") or ""
        district_raw = (
            addr.get("state_district")
            or addr.get("district")
            or addr.get("county")
            or town_city
            or ""
        )
        district = _format_district_label(district_raw)
        state = addr.get("state") or pho_state or ""
        postcode = str(addr.get("postcode") or pho_postcode or "")
        country = addr.get("country") or "India"

        nom_landmark = addr.get("amenity") or addr.get("building") or addr.get("shop") or ""
        landmark = (f"Near {nom_landmark}" if nom_landmark else "") or pho_landmark
        road = addr.get("road") or addr.get("pedestrian") or pho_road or ""
        if not landmark and road:
            landmark = road

        parts = []
        seen = set()

        def _add_part(val: str):
            v = (val or "").strip()
            if not v:
                return
            k = v.lower()
            if k not in seen:
                seen.add(k)
                parts.append(v)

        if landmark:
            _add_part(landmark)
        if road and road.lower() not in (landmark or "").lower():
            _add_part(road)
        if hamlet and hamlet.lower() != (village or "").lower():
            _add_part(hamlet)
        if village:
            _add_part(village)
        if town_city and town_city.lower() not in seen:
            _add_part(town_city)
        if taluk and taluk.lower() != district_raw.lower() and taluk.lower() not in seen:
            _add_part(taluk)
        if district:
            _add_part(district)
        if state and postcode:
            _add_part(f"{state} - {postcode}")
        elif state:
            _add_part(state)
        elif postcode:
            _add_part(postcode)
        if country:
            _add_part(country)

        full_address = ", ".join(parts) or nom_data.get("display_name", "")
        return {
            "address": full_address,
            "village": village or hamlet or town_city or "Field Area",
            "landmark": landmark,
            "district": district or _format_district_label(town_city) or "District",
            "state": state or "State",
            "postcode": postcode,
            "country": country,
            "lat": lat,
            "lng": lng,
        }

    # 2. Fallback: BigDataCloud
    try:
        url = f"https://api.bigdatacloud.net/data/reverse-geocode-client?latitude={lat}&longitude={lng}&localityLanguage=en"
        req = urllib.request.Request(url, headers={"User-Agent": "GioTag-Poultry/1.0"})
        with urllib.request.urlopen(req, timeout=3) as response:
            if response.status == 200:
                data = json.loads(response.read().decode("utf-8"))
                locality = data.get("locality") or data.get("neighbourhood") or ""
                city = data.get("city") or ""
                state = data.get("principalSubdivision") or ""
                postcode = data.get("postcode") or ""
                country = data.get("countryName") or "India"

                district = ""
                admin_levels = data.get("localityInfo", {}).get("administrative", [])
                for adm in admin_levels:
                    name = adm.get("name", "")
                    if "district" in name.lower() or adm.get("adminLevel") == 5:
                        district = name
                        break
                if not district:
                    district = _format_district_label(city or locality)

                parts = [p for p in [locality, city if city != locality else "", district if district not in [locality, city] else "", state, postcode, country] if p]
                full_address = ", ".join(parts)
                return {
                    "address": full_address,
                    "village": locality or city or "Field Area",
                    "landmark": "",
                    "district": district or "District",
                    "state": state or "State",
                    "postcode": postcode,
                    "country": country,
                    "lat": lat,
                    "lng": lng,
                }
    except Exception:
        pass

    # 3. Coordinate string fallback
    lat_card = "N" if lat >= 0 else "S"
    lng_card = "E" if lng >= 0 else "W"
    coord_str = f"{abs(lat):.6f}° {lat_card}, {abs(lng):.6f}° {lng_card}"
    return {
        "address": coord_str,
        "village": "Rural / Field Area",
        "landmark": "",
        "district": "Field District",
        "state": "State",
        "postcode": "",
        "country": "India",
        "lat": lat,
        "lng": lng,
    }


@router.get("/reverse-geocode")
async def reverse_geocode(lat: float = Query(...), lng: float = Query(...)):
    """
    Reverse-geocodes lat/lng into human-readable exact village/hamlet, landmark, district, state, and pincode.
    Combines OpenStreetMap Nominatim administrative boundaries with Photon nearby POIs/villages.
    """
    cache_key = ("v2", round(lat, 4), round(lng, 4))
    if cache_key in _GEOCODE_CACHE:
        cached = dict(_GEOCODE_CACHE[cache_key])
        cached["lat"] = lat
        cached["lng"] = lng
        return cached

    result = await run_in_threadpool(_reverse_geocode_sync, lat, lng)
    if len(_GEOCODE_CACHE) > 500:
        _GEOCODE_CACHE.clear()
    _GEOCODE_CACHE[cache_key] = dict(result)
    return result

