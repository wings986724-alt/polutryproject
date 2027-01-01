import os
import sys
import gc
import math
import uuid
import time
import json
from flask import Flask, request, render_template_string, jsonify, Response, send_from_directory
from werkzeug.utils import secure_filename
from flask_cors import CORS
import cv2
IS_CLOUD_ENV = bool(
    os.environ.get("RENDER") == "true"
    or os.environ.get("RAILWAY_ENVIRONMENT")
    or os.environ.get("RAILWAY_SERVICE_NAME")
    or os.environ.get("RAILWAY_PROJECT_ID")
)
if hasattr(cv2, 'setNumThreads'):
    cv2.setNumThreads(1 if IS_CLOUD_ENV else 2)
if os.name == 'nt':
    try:
        import ctypes
        ctypes.windll.winmm.timeBeginPeriod(1)
    except Exception:
        pass

import numpy as np

app = Flask(__name__)
CORS(app)
app.config['UPLOAD_FOLDER'] = 'uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Global reference video settings (learned from uploaded reference video)
reference_settings = {
    'roi_y1_pct': 0.10,
    'roi_y2_pct': 0.88,
    'conf_threshold': 0.35,
    'avg_hen_count': 0,
    'reference_video': None
}

current_total_count = 0
current_live_count = 0
is_video_streaming = False   # True while MJPEG stream is actively sending frames
active_stream = None

@app.route('/', methods=['GET'])
def index_route():
    return jsonify({
        "status": "online",
        "service": "GioTag AI Tracking Server",
        "version": "1.0",
        "model": os.path.basename(MODEL_PATH),
        "active_stream": active_stream
    })

# 1. Use the trained HEN_COMB YOLO model
MODEL_PATH = '/content/gdrive/MyDrive/Poultry_AI_Project/HEN_COMB_1280_TRAINING/hen_comb_1280_100ep/weights/best.pt'
_this_dir = os.path.dirname(os.path.abspath(__file__))
if not os.path.exists(MODEL_PATH):
    possible_paths = [
        os.path.join(_this_dir, 'backend', 'best_quant.onnx'),
        os.path.join(_this_dir, 'best_quant.onnx'),
        'best_quant.onnx',
        os.path.join(_this_dir, 'backend', 'best.onnx'),
        os.path.join(_this_dir, 'best.onnx'),
        'best.onnx',
        os.path.join(_this_dir, 'backend', 'best.pt'),
        os.path.join(_this_dir, 'best.pt'),
        'best.pt',
    ]
    for p in possible_paths:
        if os.path.exists(p):
            MODEL_PATH = p
            break
    else:
        nano_paths = [
            os.path.join(_this_dir, 'backend', 'yolov8n.pt'),
            os.path.join(_this_dir, 'yolov8n.pt'),
            os.path.abspath(os.path.join(os.getcwd(), 'yolov8n.pt')),
            'yolov8n.pt'
        ]
        MODEL_PATH = next((p for p in nano_paths if os.path.exists(p)), 'yolov8n.pt')

import threading

model = None
ort_session = None
ort_input_name = None
_model_init_lock = threading.Lock()

def _mjpeg_part(frame_bytes: bytes) -> bytes:
    """Format one MJPEG multipart frame with explicit Content-Length for instant browser/proxy flush."""
    return (
        b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: '
        + str(len(frame_bytes)).encode('ascii')
        + b'\r\n\r\n'
        + frame_bytes
        + b'\r\n'
    )

def get_tracking_model():
    global model, ort_session, ort_input_name
    if ort_session is not None or model is not None:
        return ort_session if ort_session is not None else model

    with _model_init_lock:
        if ort_session is not None or model is not None:
            return ort_session if ort_session is not None else model

        if MODEL_PATH.endswith('.onnx') and os.path.exists(MODEL_PATH):
            try:
                import onnxruntime as ort
                sess_opts = ort.SessionOptions()
                # Avoid hybrid-CPU cross-core thrashing on local machines (threads=2 is ~3x faster than 4)
                sess_opts.intra_op_num_threads = 1 if IS_CLOUD_ENV else min(2, os.cpu_count() or 2)
                sess_opts.inter_op_num_threads = 1
                sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                try:
                    sess_opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
                except Exception:
                    pass
                ort_session = ort.InferenceSession(MODEL_PATH, sess_opts, providers=['CPUExecutionProvider'])
                ort_input_name = ort_session.get_inputs()[0].name
                dummy = np.zeros((1, 3, 352, 352), dtype=np.float32)
                ort_session.run(None, {ort_input_name: dummy})
                print(f"[TRACKER] Direct ONNX runtime loaded & warmed up from {MODEL_PATH}!")
                return ort_session
            except Exception as e:
                print(f"[TRACKER] Notice: Direct ONNX load error: {e}")

        try:
            import sys
            b_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), 'backend'))
            if b_dir not in sys.path:
                sys.path.insert(0, b_dir)
            from app.ai.shared_model import get_shared_model
            model = get_shared_model(MODEL_PATH)
        except Exception:
            try:
                from ultralytics import YOLO
                print(f"[FLASK] Loading model directly from {MODEL_PATH}...")
                model = YOLO(MODEL_PATH, task="detect") if MODEL_PATH.endswith(".onnx") else YOLO(MODEL_PATH)
                dummy = np.zeros((352, 352, 3), dtype=np.uint8)
                model.predict(dummy, imgsz=352, conf=0.1, verbose=False)
            except Exception as e:
                print(f"[FLASK] Error loading model: {e}")
                model = None
        return model

CONF_THRESHOLD = 0.25
IOU_THRESHOLD = 0.45
MAX_LOST_FRAMES = 180
BASE_MATCH_DISTANCE = 180
MAX_FAST_MATCH_DISTANCE = 400

def center_of(box):
    return ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)

active_stream_session_id = 0
stream_registry = {}
latest_stream_sid = None

def generate_frames(video_path):
    return _sync_generate_frames(video_path, None)

def generate_frames_with_ref(video_source, ref_settings):
    return _sync_generate_frames(video_source, ref_settings)

def _sync_generate_frames(video_source, ref_settings=None, sid=None):
    global current_total_count, current_live_count, active_stream_session_id, is_video_streaming, latest_stream_sid
    import math
    import time
    import threading
    from pathlib import Path

    my_session_id = active_stream_session_id
    my_sid_gen = None
    if sid:
        my_sid_gen = int(stream_registry.get(sid, {}).get("gen", 0)) + 1
        stream_registry[sid] = {"gen": my_sid_gen, "count": 0, "live_count": 0, "is_streaming": True}
        latest_stream_sid = sid
        if len(stream_registry) > 32:
            for old_k in list(stream_registry.keys())[:-16]:
                if old_k != sid:
                    stream_registry.pop(old_k, None)
    else:
        active_stream_session_id += 1
        my_session_id = active_stream_session_id
        latest_stream_sid = None

    local_total_count = 0
    local_live_count = 0

    def _is_stream_active():
        if sid:
            return stream_registry.get(sid, {}).get("gen") == my_sid_gen
        return active_stream_session_id == my_session_id

    def _publish_counts(total_val, live_val, streaming_val):
        global current_total_count, current_live_count, is_video_streaming
        if sid:
            entry = stream_registry.get(sid)
            if entry and entry.get("gen") == my_sid_gen:
                entry["count"] = total_val
                entry["live_count"] = live_val
                entry["is_streaming"] = streaming_val
        if (sid is None and active_stream_session_id == my_session_id) or (sid is not None and latest_stream_sid == sid):
            current_total_count = total_val
            current_live_count = live_val
            is_video_streaming = streaming_val

    _publish_counts(0, 0, True)

    active_model = get_tracking_model()
    is_live = video_source == 'camera' or str(video_source) == '0'
    if is_live:
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW) if os.name == 'nt' else cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not cap.isOpened() or IS_CLOUD_ENV:
            fallback_demos = [
                os.path.abspath(os.path.join(os.path.dirname(__file__), "backend", "demo_hen_video.mp4")),
                os.path.abspath(os.path.join(os.path.dirname(__file__), "demo_hen_video.mp4")),
                os.path.abspath(os.path.join(os.getcwd(), "backend", "demo_hen_video.mp4")),
                os.path.abspath(os.path.join(os.getcwd(), "demo_hen_video.mp4")),
                os.path.abspath(os.path.join(os.path.dirname(__file__), "reference_video.mp4")),
                os.path.abspath(os.path.join(os.getcwd(), "reference_video.mp4")),
            ]
            demo = next((p for p in fallback_demos if os.path.exists(p)), None)
            if demo:
                cap = cv2.VideoCapture(demo)
                is_live = False
    else:
        actual_source = str(video_source)
        if not os.path.exists(actual_source):
            is_demo = any(k in actual_source for k in ["DJI_20260911155924_0026_S", "demo_hen_video"])
            if is_demo:
                fallback_demos = [
                    os.path.abspath(os.path.join(os.path.dirname(__file__), "sample_videos", "DJI_20260911155924_0026_S.MP4")),
                    os.path.abspath(os.path.join(os.getcwd(), "backend", "sample_videos", "DJI_20260911155924_0026_S.MP4")),
                    os.path.abspath(os.path.join(os.getcwd(), "sample_videos", "DJI_20260911155924_0026_S.MP4")),
                    os.path.abspath(os.path.join(os.path.dirname(__file__), "backend", "sample_videos", "DJI_20260911155924_0026_S.MP4")),
                    os.path.abspath(os.path.join(os.path.dirname(__file__), "backend", "demo_hen_video.mp4")),
                    os.path.abspath(os.path.join(os.path.dirname(__file__), "demo_hen_video.mp4")),
                    os.path.abspath(os.path.join(os.getcwd(), "backend", "demo_hen_video.mp4")),
                    os.path.abspath(os.path.join(os.getcwd(), "demo_hen_video.mp4")),
                    os.path.abspath(os.path.join(os.path.dirname(__file__), "reference_video.mp4")),
                    os.path.abspath(os.path.join(os.getcwd(), "reference_video.mp4")),
                ]
                demo = next((p for p in fallback_demos if os.path.exists(p)), None)
                if demo:
                    actual_source = demo

        cap = cv2.VideoCapture(actual_source)

    if not cap.isOpened():
        print(f"[TRACKER ERROR] Could not open video source: {video_source}")
        return

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if not is_live else 0
    raw_fps = cap.get(cv2.CAP_PROP_FPS)
    try:
        src_fps = float(raw_fps)
        if src_fps <= 0 or src_fps > 120 or src_fps != src_fps:
            src_fps = 30.0
    except Exception:
        src_fps = 30.0

    # True 1.0x Real-Time Normal Speed: exactly matching source recording FPS!
    if is_live:
        fps = min(30.0, max(20.0, float(src_fps)))
    else:
        fps = float(src_fps)
        if fps <= 0 or fps > 60:
            fps = 30.0
    frame_interval = 1.0 / fps

    ret, sample_frame = cap.read()
    if not ret:
        cap.release()
        return

    orig_h, orig_w = sample_frame.shape[:2]
    is_cloud = IS_CLOUD_ENV
    base_dim = 640
    if orig_w >= orig_h:
        OUT_W = base_dim
        OUT_H = int(base_dim * (orig_h / float(orig_w))) // 2 * 2
    else:
        OUT_H = base_dim
        OUT_W = int(base_dim * (orig_w / float(orig_h))) // 2 * 2
    OUT_W = max(320, OUT_W)
    OUT_H = max(240, OUT_H)

    # Optical flow grid matched to aspect ratio
    SW = 160
    SH = int(160 * (OUT_H / float(OUT_W))) // 2 * 2
    scale_x = OUT_W / float(SW)
    scale_y = OUT_H / float(SH)

    def compute_iou(b1, b2):
        ix1, iy1 = max(b1[0], b2[0]), max(b1[1], b2[1])
        ix2, iy2 = min(b1[2], b2[2]), min(b1[3], b2[3])
        iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
        inter = iw * ih
        if inter <= 0:
            return 0.0
        a1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
        a2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
        u = a1 + a2 - inter
        return inter / u if u > 0 else 0.0

    def check_comb_overlap(b1, b2, c1=None, c2=None):
        """
        Anti-duplicate & Anti-nested box validator:
        Detects if two proposals are on the same hen/comb, including nested boxes (box inside box).
        """
        if c1 is None:
            c1 = ((b1[0] + b1[2]) / 2.0, (b1[1] + b1[3]) / 2.0)
        if c2 is None:
            c2 = ((b2[0] + b2[2]) / 2.0, (b2[1] + b2[3]) / 2.0)

        # 1. Close center distance on exact same comb (within 10px; adjacent hens have combs 14-22px apart)
        dist = math.hypot(c1[0] - c2[0], c1[1] - c2[1])
        if dist < 10.0:
            return True

        # 2. Overlap, IoU & Box Containment (catches true duplicate box-inside-box without dropping neighboring hens)
        ix1, iy1 = max(b1[0], b2[0]), max(b1[1], b2[1])
        ix2, iy2 = min(b1[2], b2[2]), min(b1[3], b2[3])
        iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
        inter = iw * ih
        if inter > 0:
            a1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
            a2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
            u = a1 + a2 - inter
            iou = inter / u if u > 0 else 0.0
            min_a = min(a1, a2)
            containment = inter / min_a if min_a > 0 else 0.0
            # If standard IoU > 0.50 OR if one box is heavily nested inside the other (containment > 0.65)
            if iou > 0.50 or containment > 0.65:
                return True
            # Center of one box is inside the other box only when there is substantial geometric overlap (IoU > 0.35)
            if ((b1[0] <= c2[0] <= b1[2] and b1[1] <= c2[1] <= b1[3]) or (b2[0] <= c1[0] <= b2[2] and b2[1] <= c1[1] <= b2[3])) and iou > 0.35:
                return True

        return False

    # ─── COMB DETECTION ZONE: Dynamic bounds covering 100% of the entire inspection area
    ZONE_X1_PCT = 0.00
    ZONE_Y1_PCT = 0.00
    ZONE_X2_PCT = 1.00
    ZONE_Y2_PCT = 1.00

    if ref_settings:
        if ref_settings.get('roi_y1_pct') and ref_settings.get('reference_video'):
            ZONE_Y1_PCT = float(ref_settings['roi_y1_pct'])
        if ref_settings.get('roi_y2_pct') and ref_settings.get('reference_video'):
            ZONE_Y2_PCT = float(ref_settings['roi_y2_pct'])
        if ref_settings.get('roi_x1_pct') and ref_settings.get('reference_video'):
            ZONE_X1_PCT = float(ref_settings['roi_x1_pct'])
        if ref_settings.get('roi_x2_pct') and ref_settings.get('reference_video'):
            ZONE_X2_PCT = float(ref_settings['roi_x2_pct'])

    ZONE_X1 = int(OUT_W * ZONE_X1_PCT)
    ZONE_Y1 = int(OUT_H * ZONE_Y1_PCT)
    ZONE_X2 = int(OUT_W * ZONE_X2_PCT)
    ZONE_Y2 = int(OUT_H * ZONE_Y2_PCT)

    def is_in_zone(cx, cy):
        """Check if a comb center point is strictly inside the detection zone."""
        return ZONE_X1 <= cx <= ZONE_X2 and ZONE_Y1 <= cy <= ZONE_Y2

    MAX_COMB_W = 150   # Maximum width for hen HEAD/COMB only (scaled for display)
    MAX_COMB_H = 150   # Maximum height for hen HEAD/COMB only (scaled for display)
    MIN_COMB_SZ = 4    # Minimum comb size (captures all hen combs clearly)
    MATCH_RADIUS = 28.0  # Stable radius for tracking (prevents jumping to neighboring hen)
    NEW_HEN_MIN_DIST = 8.0  # Rejects duplicate boxes on the same hen comb while preserving adjacent hens
    MAX_LOST_MEMORY = 35  # Frame memory for lost hens before retirement

    ai_imgsz = 352 if max(orig_w, orig_h) < 1280 else 416

    def extract_combs(f_img, conf_thresh=0.045, imgsz=None, allow_rescue_fallback=False, sess_override=None):
        if imgsz is None:
            imgsz = ai_imgsz
        # Cap oversized 1080p/4K frames cleanly to 1280px max dim so cloud RAM & decode stay lean
        eh, ew = f_img.shape[:2]
        if max(ew, eh) > 1280:
            es = 1280.0 / float(max(ew, eh))
            f_img = cv2.resize(f_img, (int(round(ew * es)), int(round(eh * es))), interpolation=cv2.INTER_LINEAR)
        import sys
        _b_dir = _this_dir if os.path.isdir(os.path.join(_this_dir, "app", "ai")) else os.path.join(_this_dir, "backend")
        if _b_dir not in sys.path:
            sys.path.insert(0, _b_dir)
        from app.ai.comb_detector import extract_combs as shared_extract_combs
        return shared_extract_combs(
            f_img,
            sess_override if sess_override is not None else active_model,
            conf_thresh=conf_thresh,
            imgsz=imgsz,
            target_w=OUT_W,
            target_h=OUT_H,
            allow_rescue_fallback=allow_rescue_fallback,
        )

    # Shared lobe/neighbor geometry + persistent world Re-ID helpers
    _ai_b_dir = _this_dir if os.path.isdir(os.path.join(_this_dir, "app", "ai")) else os.path.join(_this_dir, "backend")
    if _ai_b_dir not in sys.path:
        sys.path.insert(0, _ai_b_dir)
    try:
        from app.ai.comb_detector import is_same_comb_lobe as _same_lobe
    except Exception:
        def _same_lobe(c1, c2, px1=0, px2=0, scale_factor=1.0, both_yolo=False):
            return False
    from app.ai.world_reid import (
        estimate_background_pan,
        comb_red_evidence,
        snapshot_neighbor_anchors,
        WorldLocationRegistry,
    )

    # Frame 0: Immediate comb seeding with ultra-fast ONNX model (< 200ms) on all environments
    disp0 = cv2.resize(sample_frame, (OUT_W, OUT_H), interpolation=cv2.INTER_LINEAR)
    hens = {}
    tentative_hens = {}
    retired_hens = {}
    world_reid = WorldLocationRegistry(max_entries=500)
    next_id = 1
    next_display_id = 1
    next_tentative_id = 1

    # Load precomputed deterministic video cache if available
    video_cache = None
    cache_path = None
    is_recording_cache = False

    if not is_live and actual_source and os.path.exists(actual_source):
        try:
            f_size = os.path.getsize(actual_source)
            f_base = os.path.basename(actual_source).replace('.', '_')
            import re
            clean_base = re.sub(r'[^a-zA-Z0-9_]', '_', f_base)
            # Strip per-upload timestamp prefix so re-uploading the same video ALWAYS reuses deterministic cache
            canonical_base = re.sub(r'^upload_\d+_', '', clean_base)
            possible_cache_names = [
                f"{canonical_base}_{f_size}_v24.json",
                f"{clean_base}_{f_size}_v24.json",
                f"{canonical_base}_v24.json",
            ]
            cache_dirs = [
                os.path.join(os.path.dirname(__file__), "cache_tracks"),
                os.path.join(os.getcwd(), "backend", "cache_tracks"),
                os.path.join(os.getcwd(), "cache_tracks")
            ]
            for c_dir in cache_dirs:
                for c_name in possible_cache_names:
                    candidate_p = os.path.join(c_dir, c_name)
                    if os.path.exists(candidate_p):
                        try:
                            with open(candidate_p, 'r') as cf:
                                video_cache = json.load(cf)
                            cache_path = candidate_p
                            print(f"[TRACKER] Loaded {len(video_cache)} deterministic cached AI frames from {candidate_p}")
                            break
                        except Exception:
                            pass
                if video_cache is not None:
                    break

            if video_cache is None:
                primary_cache_dir = os.path.join(os.path.dirname(__file__), "cache_tracks")
                os.makedirs(primary_cache_dir, exist_ok=True)
                cache_path = os.path.join(primary_cache_dir, f"{canonical_base}_{f_size}_v24.json")
                video_cache = {}
                is_recording_cache = True
        except Exception as e:
            print(f"[TRACKER Cache Init Note] {e}")
            video_cache = None
            is_recording_cache = False

    # Instant Frame 0 yield so browser video shows up immediately (0.02s) without black screen wait
    try:
        init_disp = disp0.copy()
        cv2.putText(init_disp, "CONNECTING AI COMB STREAM...", (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 255, 0), 2, cv2.LINE_AA)
        ret0, buf0 = cv2.imencode('.jpg', init_disp, [int(cv2.IMWRITE_JPEG_QUALITY), 50 if is_cloud else 65])
        if ret0:
            yield _mjpeg_part(buf0.tobytes())
    except Exception:
        pass

    try:
        if video_cache is not None and "0" in video_cache:
            init_dets = video_cache["0"]
        else:
            init_dets = extract_combs(sample_frame, conf_thresh=0.045)
            if is_recording_cache and video_cache is not None:
                video_cache["0"] = [
                    {'box': list(d['box']), 'center': list(d['center']), 'conf': float(d['conf']), 'comb_px': int(d.get('comb_px', 0))}
                    for d in init_dets
                ]
        init_in_zone = [
            d for d in init_dets
            if is_in_zone(d["center"][0], d["center"][1])
            and (4 <= d["center"][0] <= OUT_W - 4 and 4 <= d["center"][1] <= OUT_H - 4)
        ]
        # Strict anti-duplicate & anti-nested filter for initial hen seeding (matches render_hens)
        dedup_init = []
        for d in init_in_zone:
            c1, b1 = d["center"], d["box"]
            dup = False
            for ex in dedup_init:
                c2, b2 = ex["center"], ex["box"]
                if check_comb_overlap(b1, b2, c1, c2) or _same_lobe(c1, c2, d.get("comb_px", 0), ex.get("comb_px", 0), both_yolo=True):
                    dup = True
                    break
            if not dup:
                dedup_init.append(d)

        # STRICT SEQUENTIAL ORDERING (Left-to-Right along the cage row):
        # Combs are numbered strictly Left-to-Right without jumping or gaps (COMB #1, COMB #2, COMB #3...)
        # For portrait video (vertical), numbered strictly Top-to-Bottom
        if OUT_W < OUT_H:
            dedup_init.sort(key=lambda d: d["center"][1])
        else:
            dedup_init.sort(key=lambda d: d["center"][0])
        init_in_zone = dedup_init

        for d in init_in_zone:
            hid = next_id
            next_id += 1
            dcx, dcy = d["center"]
            hens[hid] = {
                "box": list(d["box"]),
                "center": (dcx, dcy),
                "lost": 0,
                "last_seen_fidx": 0,
                "hits": 3,
                "comb_px": int(d.get("comb_px", 0)),
                "display_id": None,
                "ai_wx": dcx,
                "ai_wy": dcy,
                "ai_last_cx": float(dcx),
                "ai_last_cy": float(dcy),
                "ai_last_pan_x": 0.0,
                "ai_last_pan_y": 0.0,
                "render_suppressed": False,
                "anchors": [],
            }
    except Exception as e:
        print(f"[TRACKER Frame 0 Note] {e}")

    local_total_count = max(0, next_display_id - 1)
    local_live_count = len(hens)
    _publish_counts(local_total_count, local_live_count, True)
    poultry_confirmed_in_video = len(hens) >= 1

    # Enable 1ms high-precision timer on Windows so video NEVER stutters or drops frames
    import ctypes
    if hasattr(ctypes, 'windll'):
        try:
            ctypes.windll.winmm.timeBeginPeriod(1)
        except Exception:
            pass

    # Single high-speed 4-thread ONNX background worker (avoids dual-session cache/GIL contention)
    ai_lock = threading.Lock()
    ai_frame = None
    ai_frame_idx = 0
    ai_results = None
    ai_result_fidx = 0
    ai_busy = False
    ai_running = True
    last_ai_sent_fidx = -4
    last_ai_done_fidx = 0
    ai_update_gap = 7

    if is_live:
        def ai_worker_proc():
            nonlocal ai_frame, ai_frame_idx, ai_results, ai_result_fidx, ai_busy, ai_running, poultry_confirmed_in_video
            while ai_running and _is_stream_active():
                img_to_run = None
                run_fidx = 0
                with ai_lock:
                    if ai_frame is not None:
                        img_to_run = ai_frame
                        run_fidx = ai_frame_idx
                        ai_frame = None
                        ai_busy = True
                if img_to_run is None:
                    time.sleep(0.004)
                    continue
                try:
                    fresh_dets = extract_combs(
                        img_to_run,
                        conf_thresh=0.045,
                        allow_rescue_fallback=poultry_confirmed_in_video,
                    )
                    if any(float(d.get("conf", 0.0)) != 0.55 for d in fresh_dets):
                        poultry_confirmed_in_video = True
                    if is_recording_cache and video_cache is not None:
                        video_cache[str(run_fidx)] = [
                            {'box': list(d['box']), 'center': list(d['center']), 'conf': float(d['conf']), 'comb_px': int(d.get('comb_px', 0))}
                            for d in fresh_dets
                        ]
                    with ai_lock:
                        ai_results = fresh_dets
                        ai_result_fidx = run_fidx
                except Exception:
                    pass
                finally:
                    with ai_lock:
                        ai_busy = False
                time.sleep(0.002 if is_cloud else 0.004)

        threading.Thread(target=ai_worker_proc, daemon=True).start()

    f_idx = 0
    step_no = 0
    skipped_renders = 0
    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 48 if is_cloud else 58]
    prev_gray = cv2.cvtColor(disp0, cv2.COLOR_BGR2GRAY)
    start_wall = None
    cum_pan_x = 0.0
    cum_pan_y = 0.0
    ai_pan_dx = 0.0
    ai_pan_dy = 0.0
    pan_pts = None
    pan_history = {0: (0.0, 0.0)}

    try:
        while cap.isOpened():
            if not _is_stream_active():
                print(f"[STREAM] Stream sid={sid or my_session_id} superseded, exiting.")
                break

            if start_wall is None:
                start_wall = time.time()

            t_frame_start = time.time()

            ret, frame = cap.read()
            if not ret:
                print(f"[STREAM COMPLETED] Video completed 1 full pass ({f_idx} frames). Final Total Count: {local_total_count}")
                if is_recording_cache and cache_path and video_cache:
                    try:
                        with open(cache_path, 'w') as cf:
                            json.dump(video_cache, cf)
                        print(f"[TRACKER] Saved {len(video_cache)} deterministic cached AI frames to {cache_path}")
                        is_recording_cache = False
                    except Exception as e:
                        print(f"[TRACKER Cache Save Note] {e}")

                # Video ended — freeze last frame for 1 second then stop cleanly.
                # NO looping: 5-sec video plays 5 sec then stops.
                _publish_counts(local_total_count, local_live_count, False)
                try:
                    if 'frame_bytes' in locals() and frame_bytes:
                        for _ in range(10):   # ~1 second of last frame
                            if not _is_stream_active():
                                break
                            time.sleep(0.1)
                            yield _mjpeg_part(frame_bytes)
                except Exception:
                    pass
                break

            f_idx += 1
            step_no += 1

            display = cv2.resize(frame, (OUT_W, OUT_H), interpolation=cv2.INTER_LINEAR)
            gray = cv2.cvtColor(display, cv2.COLOR_BGR2GRAY)

            # 1. Global background pan estimation + multi-point Lucas-Kanade Optical Flow propagation
            active_ids = [hid for hid, h in hens.items() if (f_idx - h.get("last_seen_fidx", f_idx)) <= 35]
            tent_ids = list(tentative_hens.keys())
            cam_dx, cam_dy = 0.0, 0.0
            valid_pan = False
            if prev_gray is not None:
                cam_dx, cam_dy, valid_pan, pan_pts = estimate_background_pan(prev_gray, gray, pan_pts)
                if valid_pan:
                    cum_pan_x += cam_dx
                    cum_pan_y += cam_dy
                    ai_pan_dx += cam_dx
                    ai_pan_dy += cam_dy
                pan_history[f_idx] = (cum_pan_x, cum_pan_y)
                if len(pan_history) > 150:
                    oldest_k = f_idx - 150
                    for pk in list(pan_history.keys()):
                        if pk < oldest_k:
                            del pan_history[pk]

                hen_shifts = {hid: [] for hid in active_ids}
                tent_shifts = {tid: [] for tid in tent_ids}
                pts_in = []
                pt_map = []
                for hid in active_ids:
                    cx, cy = hens[hid]["center"]
                    bw_box = hens[hid]["box"][2] - hens[hid]["box"][0]
                    bh = hens[hid]["box"][3] - hens[hid]["box"][1]
                    pts_in.append([[cx, cy]])
                    pt_map.append(("hen", hid))
                    pts_in.append([[cx, cy - bh * 0.18]])
                    pt_map.append(("hen", hid))
                    pts_in.append([[cx, cy + bh * 0.15]])
                    pt_map.append(("hen", hid))
                    pts_in.append([[cx - bw_box * 0.16, cy]])
                    pt_map.append(("hen", hid))
                    pts_in.append([[cx + bw_box * 0.16, cy]])
                    pt_map.append(("hen", hid))
                for tid in tent_ids:
                    tcx, tcy = tentative_hens[tid]["center"]
                    pts_in.append([[tcx, tcy]])
                    pt_map.append(("tent", tid))

                if pts_in and float(np.std(gray)) >= 12.0 and float(np.std(prev_gray)) >= 12.0:
                    pts_in_arr = np.array(pts_in, dtype=np.float32)
                    pts_out, status, _ = cv2.calcOpticalFlowPyrLK(
                        prev_gray, gray, pts_in_arr, None,
                        winSize=(21, 21), maxLevel=3,
                        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03)
                    )
                    for i, (kind, key_id) in enumerate(pt_map):
                        if status[i][0] == 1:
                            dx = float(pts_out[i][0][0] - pts_in_arr[i][0][0])
                            dy = float(pts_out[i][0][1] - pts_in_arr[i][0][1])
                            if abs(dx) <= 45.0 and abs(dy) <= 45.0:
                                if kind == "hen":
                                    hen_shifts[key_id].append((dx, dy))
                                else:
                                    tent_shifts[key_id].append((dx, dy))

                pan_mag = math.hypot(cam_dx, cam_dy)
                for hid, shifts in hen_shifts.items():
                    if len(shifts) >= 1 and valid_pan:
                        mdx = float(np.median([s[0] for s in shifts]))
                        mdy = float(np.median([s[1] for s in shifts]))
                        # Prevent white vertical cage wires from pinning a panning comb box behind global camera pan
                        if pan_mag >= 0.4 and math.hypot(mdx - cam_dx, mdy - cam_dy) > max(3.8, pan_mag * 0.65):
                            mdx, mdy = cam_dx, cam_dy
                    elif valid_pan and (abs(cam_dx) > 0.1 or abs(cam_dy) > 0.1):
                        mdx, mdy = cam_dx, cam_dy
                    else:
                        continue
                    b = hens[hid]["box"]
                    new_box = [b[0] + mdx, b[1] + mdy, b[2] + mdx, b[3] + mdy]
                    ncx = (new_box[0] + new_box[2]) / 2.0
                    ncy = (new_box[1] + new_box[3]) / 2.0
                    # Clamp unconfirmed LK drift relative to AI-grounded world coordinate so boxes never climb tiers onto feathers
                    awx = hens[hid].get("ai_wx")
                    awy = hens[hid].get("ai_wy")
                    if awx is not None and awy is not None:
                        ref_x = awx + cum_pan_x
                        ref_y = awy + cum_pan_y
                        wdrift = math.hypot(ncx - ref_x, ncy - ref_y)
                        if wdrift > 50.0:
                            s_clamp = 50.0 / wdrift
                            cl_cx = ref_x + (ncx - ref_x) * s_clamp
                            cl_cy = ref_y + (ncy - ref_y) * s_clamp
                            hw_b = (new_box[2] - new_box[0]) / 2.0
                            hh_b = (new_box[3] - new_box[1]) / 2.0
                            new_box = [cl_cx - hw_b, cl_cy - hh_b, cl_cx + hw_b, cl_cy + hh_b]
                            ncx, ncy = cl_cx, cl_cy
                    hens[hid]["box"] = new_box
                    hens[hid]["center"] = (ncx, ncy)

                for tid, shifts in tent_shifts.items():
                    if len(shifts) >= 1 and valid_pan:
                        mdx, mdy = shifts[0]
                        if pan_mag >= 0.4 and math.hypot(mdx - cam_dx, mdy - cam_dy) > max(3.8, pan_mag * 0.65):
                            mdx, mdy = cam_dx, cam_dy
                    elif valid_pan and (abs(cam_dx) > 0.1 or abs(cam_dy) > 0.1):
                        mdx, mdy = cam_dx, cam_dy
                    else:
                        continue
                    tb = tentative_hens[tid]["box"]
                    tentative_hens[tid]["box"] = [tb[0] + mdx, tb[1] + mdy, tb[2] + mdx, tb[3] + mdy]
                    tentative_hens[tid]["center"] = (
                        (tentative_hens[tid]["box"][0] + tentative_hens[tid]["box"][2]) / 2.0,
                        (tentative_hens[tid]["box"][1] + tentative_hens[tid]["box"][3]) / 2.0
                    )

                if valid_pan and (abs(cam_dx) > 0.1 or abs(cam_dy) > 0.1):
                    # Keep temporarily occluded hens panning smoothly with the camera instead of freezing behind
                    for hid, h_info in hens.items():
                        if hid not in hen_shifts:
                            hb = h_info["box"]
                            h_info["box"] = [hb[0] + cam_dx, hb[1] + cam_dy, hb[2] + cam_dx, hb[3] + cam_dy]
                            h_info["center"] = (
                                (h_info["box"][0] + h_info["box"][2]) / 2.0,
                                (h_info["box"][1] + h_info["box"][3]) / 2.0,
                            )

                # Red-comb chromaticity guard on unconfirmed LK frames: hide & retire feather/wire drift promptly
                for hid, h_info in hens.items():
                    unconfirmed_age = f_idx - h_info.get("last_seen_fidx", f_idx)
                    if unconfirmed_age >= 6 and not h_info.get("render_suppressed", False):
                        red_px, _ = comb_red_evidence(display, h_info["box"], expand_px=8)
                        if red_px < 12:
                            h_info["render_suppressed"] = True
                            h_info["lost"] += 2

            prev_gray = gray

            # 2. Integrate fresh YOLO comb detections:
            # - Cached videos: replay deterministic cached detections at 30 FPS
            # - Uncached uploaded videos (first pass): run frame-exact synchronous AI every 7 frames
            #   (lag = 0 -> zero cage-wire drift, bit-for-bit identical boxes on Localhost & Railway)
            # - Live camera: non-blocking async AI worker with pan-lag compensation
            fresh = None
            lag_dx, lag_dy = 0.0, 0.0
            if not is_recording_cache and video_cache is not None and str(f_idx) in video_cache:
                fresh = video_cache[str(f_idx)]
                ai_update_gap = max(1, f_idx - last_ai_done_fidx)
                last_ai_done_fidx = f_idx
            elif is_recording_cache:
                if f_idx == 1 or (f_idx - last_ai_done_fidx) >= 7:
                    t_ai0 = time.time()
                    try:
                        fresh = extract_combs(
                            frame,
                            conf_thresh=0.045,
                            allow_rescue_fallback=poultry_confirmed_in_video,
                        )
                    except Exception:
                        fresh = []
                    start_wall += (time.time() - t_ai0)
                    if any(float(d.get("conf", 0.0)) != 0.55 for d in fresh):
                        poultry_confirmed_in_video = True
                    if video_cache is not None:
                        video_cache[str(f_idx)] = [
                            {'box': list(d['box']), 'center': list(d['center']), 'conf': float(d['conf']), 'comb_px': int(d.get('comb_px', 0))}
                            for d in fresh
                        ]
                    ai_update_gap = max(1, f_idx - last_ai_done_fidx)
                    last_ai_done_fidx = f_idx
            elif is_live:
                with ai_lock:
                    if ai_results is not None:
                        fresh = ai_results
                        ref_fidx = ai_result_fidx
                        ai_results = None
                        ai_update_gap = max(1, ref_fidx - last_ai_done_fidx)
                        last_ai_done_fidx = ref_fidx
                        if ref_fidx in pan_history:
                            px0, py0 = pan_history[ref_fidx]
                            lag_dx = cum_pan_x - px0
                            lag_dy = cum_pan_y - py0

            if fresh is not None and (abs(lag_dx) > 0.2 or abs(lag_dy) > 0.2):
                fresh = [
                    {
                        **d,
                        "box": [d["box"][0] + lag_dx, d["box"][1] + lag_dy, d["box"][2] + lag_dx, d["box"][3] + lag_dy],
                        "center": (d["center"][0] + lag_dx, d["center"][1] + lag_dy),
                    }
                    for d in fresh
                ]

            if fresh is not None:
                matched_dets = set()
                used_hens = set()
                pan_step_mag = math.hypot(ai_pan_dx, ai_pan_dy)
                stage1_dist = min(68.0, 48.0 + pan_step_mag * 0.45)
                stage1_wide = min(82.0, 60.0 + pan_step_mag * 0.55)

                cands = []
                for d_idx, d in enumerate(fresh):
                    dcx, dcy = d["center"]
                    for hid, h in hens.items():
                        if (f_idx - h.get("last_seen_fidx", f_idx)) > 65:
                            continue
                        hx, hy = h["center"]
                        dist = math.hypot(dcx - hx, dcy - hy)
                        iou = compute_iou(d["box"], h["box"])
                        is_ov = check_comb_overlap(d["box"], h["box"], d["center"], h["center"])
                        max_px = max(int(h.get("comb_px", 0)), int(d.get("comb_px", 0)))
                        dx = abs(dcx - hx)
                        dy = abs(dcy - hy)
                        same_large_comb = (max_px >= 4800 and dx <= 70.0 and dy <= 82.0) or (max_px >= 2400 and dx <= 42.0 and dy <= 42.0)
                        if is_ov or same_large_comb or dist <= stage1_dist or (dist <= stage1_wide and (iou >= 0.05 or max_px >= 2400)):
                            cost = (1.0 - iou) * 0.35 + (dist / 85.0) * 0.65
                            cands.append((cost, d_idx, hid))

                cands.sort(key=lambda x: x[0])
                for cost, d_idx, hid in cands:
                    if d_idx in matched_dets or hid in used_hens:
                        continue
                    matched_dets.add(d_idx)
                    used_hens.add(hid)
                    d = fresh[d_idx]
                    nb = d["box"]
                    ob = hens[hid]["box"]
                    # Snap tightly onto fresh comb detection so LK drift on white feathers clears immediately
                    hens[hid]["box"] = [
                        0.85 * nb[0] + 0.15 * ob[0],
                        0.85 * nb[1] + 0.15 * ob[1],
                        0.85 * nb[2] + 0.15 * ob[2],
                        0.85 * nb[3] + 0.15 * ob[3],
                    ]
                    hens[hid]["center"] = (
                        (hens[hid]["box"][0] + hens[hid]["box"][2]) / 2.0,
                        (hens[hid]["box"][1] + hens[hid]["box"][3]) / 2.0
                    )
                    hens[hid]["lost"] = 0
                    hens[hid]["render_suppressed"] = False
                    hens[hid]["last_seen_fidx"] = f_idx
                    hens[hid]["hits"] = hens[hid].get("hits", 0) + 1
                    hens[hid]["ai_wx"] = d["center"][0] - cum_pan_x
                    hens[hid]["ai_wy"] = d["center"][1] - cum_pan_y
                    hens[hid]["ai_last_cx"] = float(d["center"][0])
                    hens[hid]["ai_last_cy"] = float(d["center"][1])
                    hens[hid]["ai_last_pan_x"] = cum_pan_x
                    hens[hid]["ai_last_pan_y"] = cum_pan_y
                    if int(d.get("comb_px", 0)) > int(hens[hid].get("comb_px", 0)):
                        hens[hid]["comb_px"] = int(d.get("comb_px", 0))
                    world_reid.pop_by_display_id(hens[hid].get("display_id"))

                for hid in hens:
                    if hid not in used_hens:
                        hens[hid]["lost"] += 1

                # Stage 2: Re-attach local active hens, Re-ID via persistent WorldLocationRegistry, then tentative/new
                updated_tentative = set()
                fresh_indices = list(range(len(fresh)))
                if OUT_W < OUT_H:
                    fresh_indices.sort(key=lambda idx: fresh[idx]["center"][1])
                else:
                    fresh_indices.sort(key=lambda idx: fresh[idx]["center"][0])

                reid_candidate_indices = []
                for d_idx in fresh_indices:
                    d = fresh[d_idx]
                    if d_idx in matched_dets:
                        continue
                    dcx, dcy = d["center"]
                    det_conf = float(d.get("conf", 0.0))
                    det_px = int(d.get("comb_px", 0))
                    if not is_in_zone(dcx, dcy):
                        continue
                    border_x = 5 if (det_conf >= 0.25 and det_px >= 1100) else 8
                    border_y = 6 if (det_conf >= 0.25 and det_px >= 1100) else 10
                    if not (border_x <= dcx <= OUT_W - border_x and border_y <= dcy <= OUT_H - border_y):
                        continue

                    # Anti-duplicate & Anti-reboxing without stealing distinct neighbor hens
                    matched_existing = None
                    best_unmatched_dist = 1e9
                    for hid, h in hens.items():
                        if (f_idx - h.get("last_seen_fidx", f_idx)) <= 65:
                            dx = abs(dcx - h["center"][0])
                            dy = abs(dcy - h["center"][1])
                            same_lobe = _same_lobe(d["center"], h["center"], det_px, h.get("comb_px", 0), both_yolo=False)
                            if check_comb_overlap(d["box"], h["box"], d["center"], h["center"]) or same_lobe or math.hypot(dx, dy) < 28.0:
                                matched_existing = hid
                                break
                            if hid not in used_hens:
                                d_lost = math.hypot(dx, dy)
                                reattach_lim = min(68.0, 52.0 + pan_step_mag * 0.4) if h["lost"] >= 2 else 46.0
                                if d_lost <= reattach_lim and d_lost < best_unmatched_dist:
                                    best_unmatched_dist = d_lost
                                    matched_existing = hid
                    if matched_existing is not None:
                        used_hens.add(matched_existing)
                        hens[matched_existing]["box"] = list(d["box"])
                        hens[matched_existing]["center"] = tuple(d["center"])
                        hens[matched_existing]["lost"] = 0
                        hens[matched_existing]["render_suppressed"] = False
                        hens[matched_existing]["last_seen_fidx"] = f_idx
                        hens[matched_existing]["hits"] = hens[matched_existing].get("hits", 0) + 1
                        hens[matched_existing]["ai_wx"] = dcx - cum_pan_x
                        hens[matched_existing]["ai_wy"] = dcy - cum_pan_y
                        hens[matched_existing]["ai_last_cx"] = float(dcx)
                        hens[matched_existing]["ai_last_cy"] = float(dcy)
                        hens[matched_existing]["ai_last_pan_x"] = cum_pan_x
                        hens[matched_existing]["ai_last_pan_y"] = cum_pan_y
                        if det_px > int(hens[matched_existing].get("comb_px", 0)):
                            hens[matched_existing]["comb_px"] = det_px
                        world_reid.pop_by_display_id(hens[matched_existing].get("display_id"))
                        continue

                    is_body = any(
                        (abs(dcx - h["center"][0]) <= 12.0 and 6.0 <= (dcy - h["center"][1]) <= 16.0 and det_px < 2)
                        for h in hens.values() if h["lost"] <= 20
                    )
                    if is_body:
                        continue

                    reid_candidate_indices.append(d_idx)

                # Persistent World-Location + Neighbor-Anchor Re-ID: reclaims original IDs after hiding or panning back!
                reclaimed_pairs = world_reid.match_detections(
                    reid_candidate_indices, fresh, hens, cum_pan_x, cum_pan_y, OUT_W, OUT_H
                )
                reclaimed_det_set = set()
                for d_idx, rec in reclaimed_pairs:
                    reclaimed_det_set.add(d_idx)
                    d = fresh[d_idx]
                    dcx, dcy = d["center"]
                    hid = rec["hid"]
                    hens[hid] = {
                        "box": list(d["box"]),
                        "center": (dcx, dcy),
                        "lost": 0,
                        "last_seen_fidx": f_idx,
                        "hits": max(3, int(rec.get("hits", 2))),
                        "comb_px": max(int(d.get("comb_px", 0)), int(rec.get("comb_px", 0))),
                        "display_id": rec["display_id"],
                        "ai_wx": dcx - cum_pan_x,
                        "ai_wy": dcy - cum_pan_y,
                        "ai_last_cx": float(dcx),
                        "ai_last_cy": float(dcy),
                        "ai_last_pan_x": cum_pan_x,
                        "ai_last_pan_y": cum_pan_y,
                        "render_suppressed": False,
                        "anchors": rec.get("anchors", []),
                    }

                tent_rad = min(90.0, 38.0 + pan_step_mag * 0.55)
                for d_idx in reid_candidate_indices:
                    if d_idx in reclaimed_det_set:
                        continue
                    d = fresh[d_idx]
                    dcx, dcy = d["center"]
                    det_conf = float(d.get("conf", 0.0))
                    det_px = int(d.get("comb_px", 0))
                    is_strong_comb = (det_conf != 0.55 and (
                        (det_conf >= 0.48 and det_px >= 850)
                        or (det_conf >= 0.42 and 12 <= dcx <= OUT_W - 12 and 10 <= dcy <= OUT_H - 10)
                    ))
                    if is_strong_comb:
                        hid = next_id
                        next_id += 1
                        hens[hid] = {
                            "box": list(d["box"]),
                            "center": (dcx, dcy),
                            "lost": 0,
                            "last_seen_fidx": f_idx,
                            "hits": 2,
                            "comb_px": det_px,
                            "display_id": None,
                            "ai_wx": dcx - cum_pan_x,
                            "ai_wy": dcy - cum_pan_y,
                            "ai_last_cx": float(dcx),
                            "ai_last_cy": float(dcy),
                            "ai_last_pan_x": cum_pan_x,
                            "ai_last_pan_y": cum_pan_y,
                            "render_suppressed": False,
                            "anchors": [],
                        }
                        continue

                    best_tid = None
                    best_tdist = tent_rad
                    for tid, tdata in tentative_hens.items():
                        tdist = math.hypot(dcx - tdata["center"][0], dcy - tdata["center"][1])
                        if tdist < best_tdist:
                            best_tdist = tdist
                            best_tid = tid

                    if best_tid is not None:
                        updated_tentative.add(best_tid)
                        t = tentative_hens[best_tid]
                        t["hits"] += 1
                        t["lost"] = 0
                        t["center"] = tuple(d["center"])
                        t["box"] = list(d["box"])
                        if t["hits"] >= 2:
                            hid = next_id
                            next_id += 1
                            hens[hid] = {
                                "box": list(d["box"]),
                                "center": (dcx, dcy),
                                "lost": 0,
                                "last_seen_fidx": f_idx,
                                "hits": t["hits"],
                                "comb_px": det_px,
                                "display_id": None,
                                "ai_wx": dcx - cum_pan_x,
                                "ai_wy": dcy - cum_pan_y,
                                "ai_last_cx": float(dcx),
                                "ai_last_cy": float(dcy),
                                "ai_last_pan_x": cum_pan_x,
                                "ai_last_pan_y": cum_pan_y,
                                "render_suppressed": False,
                                "anchors": [],
                            }
                            del tentative_hens[best_tid]
                    else:
                        tid = next_tentative_id
                        next_tentative_id += 1
                        tentative_hens[tid] = {
                            "box": list(d["box"]),
                            "center": tuple(d["center"]),
                            "lost": 0,
                            "hits": 1
                        }
                        updated_tentative.add(tid)

                for tid in list(tentative_hens.keys()):
                    if tid not in updated_tentative:
                        tentative_hens[tid]["lost"] += 1
                        if tentative_hens[tid]["lost"] >= 2:
                            del tentative_hens[tid]

                ai_pan_dx = 0.0
                ai_pan_dy = 0.0

                for hid, h in hens.items():
                    if h.get("display_id") is not None and h["lost"] <= 1:
                        h["anchors"] = snapshot_neighbor_anchors(
                            hid, h["center"][0], h["center"][1], hens
                        )

            # 3. Dispatch crisp frame when AI worker is ready (live camera only)
            if is_live:
                if (f_idx - last_ai_sent_fidx) >= 2:
                    with ai_lock:
                        if not ai_busy and ai_frame is None:
                            ai_frame = frame.copy()
                            ai_frame_idx = f_idx
                            last_ai_sent_fidx = f_idx

            # 4. Persistent Whole-Session Retirement (never forget numbered hens on exit or occlusion)
            for hid in list(hens.keys()):
                b = hens[hid]["box"]
                cx, cy = hens[hid]["center"]
                exited_screen = (cx < 2 or cx > OUT_W - 2 or cy < 2 or cy > OUT_H - 2 or
                                 b[2] < 2 or b[0] > OUT_W - 2 or b[3] < 2 or b[1] > OUT_H - 2)
                lost_too_long = (f_idx - hens[hid].get("last_seen_fidx", f_idx)) > 65
                if exited_screen or lost_too_long:
                    if hens[hid].get("display_id") is not None:
                        world_reid.archive(
                            hid,
                            hens[hid],
                            cum_pan_x,
                            cum_pan_y,
                            f_idx,
                            hens,
                            reason="exited" if exited_screen else "lost",
                        )
                    del hens[hid]

            # 5. Visible hens: tighter persistence + chromaticity check so drifted boxes never show
            stale_limit = max(12, min(18, ai_update_gap + 9))
            candidate_hens = [
                hid for hid, h in hens.items()
                if not h.get("render_suppressed", False) and
                   (f_idx - h.get("last_seen_fidx", f_idx)) <= (stale_limit if h.get("hits", 0) >= 2 else min(8, ai_update_gap + 2)) and
                   (4 <= h["center"][0] <= OUT_W - 4 and 4 <= h["center"][1] <= OUT_H - 4) and
                   (min(OUT_W - 1, int(h["box"][2])) - max(0, int(h["box"][0])) >= 4) and
                   (min(OUT_H - 1, int(h["box"][3])) - max(0, int(h["box"][1])) >= 4)
            ]
            # Spatial deduplication (keep distinct neighboring cage hens; prefer already-numbered hens first)
            candidate_hens.sort(key=lambda hid: (
                0 if hens[hid].get("display_id") is not None else 1,
                hens[hid]["lost"],
                -hens[hid].get("hits", 0),
                hens[hid]["center"][1],
            ))
            render_hens = []
            for hid in candidate_hens:
                b1 = hens[hid]["box"]
                c1 = hens[hid]["center"]
                overlap = False
                for r_hid in render_hens:
                    b2 = hens[r_hid]["box"]
                    c2 = hens[r_hid]["center"]
                    if check_comb_overlap(b1, b2, c1, c2) or _same_lobe(c1, c2, hens[hid].get("comb_px", 0), hens[r_hid].get("comb_px", 0), both_yolo=False):
                        overlap = True
                        break
                if not overlap:
                    render_hens.append(hid)

            # 1.00x Real-Time Wall-Clock Sync (check BEFORE allocating new display_ids so skipped frames never mint invisible IDs):
            # Skip JPEG drawing/encoding/yielding for up to 2 catch-up frames if behind real-time,
            # while ALWAYS keeping full Optical Flow + AI tracking updated every frame (zero accuracy change).
            if not is_live:
                target_wall = start_wall + (f_idx * frame_interval)
                if (time.time() - target_wall) > frame_interval * 1.5 and skipped_renders < 2:
                    skipped_renders += 1
                    continue
            skipped_renders = 0

            # Filter drawable boxes BEFORE allocating new sequential display IDs so zero sequence gaps occur
            render_hens = [
                hid for hid in render_hens
                if min(OUT_W - 1, int(hens[hid]["box"][2])) - max(0, int(hens[hid]["box"][0])) >= 4
                and min(OUT_H - 1, int(hens[hid]["box"][3])) - max(0, int(hens[hid]["box"][1])) >= 4
            ]

            # Assign strictly continuous 1, 2, 3...n display IDs ONLY when a comb is actually rendered on screen
            new_render_hids = [hid for hid in render_hens if hens[hid].get("display_id") is None]
            if new_render_hids:
                if OUT_W < OUT_H:
                    new_render_hids.sort(key=lambda hid: hens[hid]["center"][1])
                else:
                    new_render_hids.sort(key=lambda hid: hens[hid]["center"][0])
                for hid in new_render_hids:
                    hens[hid]["display_id"] = next_display_id
                    next_display_id += 1
                for hid in new_render_hids:
                    hens[hid]["anchors"] = snapshot_neighbor_anchors(
                        hid, hens[hid]["center"][0], hens[hid]["center"][1], hens
                    )

            # Sort for stable rendering order by displayed sequential number
            render_hens.sort(key=lambda hid: hens[hid].get("display_id") or hid)

            local_live_count = len(render_hens)
            local_total_count = max(0, next_display_id - 1)
            _publish_counts(local_total_count, local_live_count, True)

            # ─── DRAW DETECTION ZONE (Visual boundary & exterior dimming only if cropped) ───
            if ZONE_X1 > 0 or ZONE_Y1 > 0 or ZONE_X2 < OUT_W or ZONE_Y2 < OUT_H:
                zone_overlay = display.copy()
                cv2.rectangle(zone_overlay, (0, 0), (OUT_W, ZONE_Y1), (0, 0, 0), -1)
                cv2.rectangle(zone_overlay, (0, ZONE_Y2), (OUT_W, OUT_H), (0, 0, 0), -1)
                cv2.rectangle(zone_overlay, (0, ZONE_Y1), (ZONE_X1, ZONE_Y2), (0, 0, 0), -1)
                cv2.rectangle(zone_overlay, (ZONE_X2, ZONE_Y1), (OUT_W, ZONE_Y2), (0, 0, 0), -1)
                cv2.addWeighted(zone_overlay, 0.25, display, 0.75, 0, display)

            # Zone yellow border & label
            cv2.rectangle(display, (ZONE_X1, ZONE_Y1), (ZONE_X2, ZONE_Y2), (0, 240, 255), 2)
            cv2.putText(display, "DETECTION ZONE", (ZONE_X1 + 6, ZONE_Y1 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 240, 255), 1, cv2.LINE_AA)

            # Render Hen Head Bounding Boxes with permanent unique sequential IDs
            for hid in render_hens:
                disp_b = hens[hid]["box"]
                x1, y1, x2, y2 = map(int, disp_b)
                x1 = max(0, min(OUT_W - 1, x1))
                y1 = max(0, min(OUT_H - 1, y1))
                x2 = max(0, min(OUT_W - 1, x2))
                y2 = max(0, min(OUT_H - 1, y2))
                bw, bh = x2 - x1, y2 - y1
                if bw < 4 or bh < 4:
                    continue

                cx_dot = (x1 + x2) // 2
                cy_dot = (y1 + y2) // 2

                # 1. Glowing green box outline strictly around the hen's comb
                cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 0), 2)

                # 2. White corner brackets
                c_len = max(3, int(min(bw, bh) * 0.25))
                for px, py, dx, dy in [(x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)]:
                    cv2.line(display, (px, py), (px + dx * c_len, py), (255, 255, 255), 2, cv2.LINE_AA)
                    cv2.line(display, (px, py), (px, py + dy * c_len), (255, 255, 255), 2, cv2.LINE_AA)

                # 3. Center target reticle dot
                cv2.circle(display, (cx_dot, cy_dot), 2, (0, 255, 0), -1)
                cv2.circle(display, (cx_dot, cy_dot), 1, (255, 255, 255), -1)

                # 4. Solid green badge COMB #{display_id} (PERMANENT CONTINUOUS SEQUENTIAL ID 1,2,3...n)
                disp_num = hens[hid].get("display_id") or hid
                lbl_text = f"COMB #{disp_num}"
                (tw, th), _ = cv2.getTextSize(lbl_text, cv2.FONT_HERSHEY_SIMPLEX, 0.35, 1)
                badge_y1 = max(0, y1 - th - 5)
                badge_y2 = y1
                badge_x1 = x1
                badge_x2 = min(OUT_W - 1, x1 + tw + 6)
                cv2.rectangle(display, (badge_x1, badge_y1), (badge_x2, badge_y2), (0, 255, 0), -1)
                cv2.putText(display, lbl_text, (badge_x1 + 3, badge_y2 - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 0), 1, cv2.LINE_AA)

            # Top-Left Telemetry HUD (smooth continuous time display)
            time_s = (f_idx / fps) if fps > 0 else 0.0
            total_sec = (total_frames / fps) if (total_frames and fps > 0) else 5.0
            cv2.rectangle(display, (8, 12), (210, 78), (0, 0, 0), -1)
            cv2.rectangle(display, (8, 12), (210, 78), (0, 255, 0), 1)
            cv2.putText(display, f"TIME: {time_s:.1f}s / {total_sec:.1f}s", (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (220, 220, 220), 1, cv2.LINE_AA)
            cv2.putText(display, f"LIVE COMBS: {local_live_count}", (14, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 255, 0), 2, cv2.LINE_AA)
            cv2.putText(display, f"TOTAL COUNTED: {local_total_count}", (14, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (0, 215, 255), 2, cv2.LINE_AA)

            ret2, buffer = cv2.imencode('.jpg', display, encode_param)
            frame_bytes = buffer.tobytes()

            if not is_live:
                # Exact 1.0x wall-clock pacing WITHOUT skipping optical-flow frames (keeps pan tracking 100% synced)
                now = time.time()
                target_wall = start_wall + (f_idx * frame_interval)
                sleep_time = target_wall - now
                if sleep_time > 0.002:
                    time.sleep(sleep_time)
            else:
                time.sleep(0.002)

            
            yield _mjpeg_part(frame_bytes)
    finally:
        ai_running = False
        try:
            cap.release()
        except Exception:
            pass
        gc.collect()
        if hasattr(ctypes, 'windll'):
            try:
                ctypes.windll.winmm.timeEndPeriod(1)
            except Exception:
                pass

def analyze_reference_video(video_path):
    """Analyze reference video: sample frames, run YOLO, extract average
    detection zone and hen count to tune live camera parameters."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError("Cannot open reference video")
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    
    sample_count = min(30, max(5, total_frames // 30))
    sample_interval = max(1, total_frames // sample_count)
    
    all_centers_y = []
    hen_counts_per_frame = []
    all_confs = []
    
    frame_idx = 0
    analyzed = 0
    
    while analyzed < sample_count:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret:
            break
        
        if model is not None:
            results = model.predict(frame, verbose=False, conf=0.25, iou=0.45, imgsz=640)
            if results and results[0].boxes is not None:
                boxes = results[0].boxes.xyxy.cpu().numpy()
                confs = results[0].boxes.conf.cpu().numpy()
                count = 0
                for box, conf in zip(boxes, confs):
                    if conf < 0.25:
                        continue
                    x1, y1, x2, y2 = box
                    cy = (y1 + y2) / 2.0
                    cy_pct = cy / frame_h
                    all_centers_y.append(cy_pct)
                    all_confs.append(float(conf))
                    count += 1
                hen_counts_per_frame.append(count)
        
        frame_idx += sample_interval
        analyzed += 1
    
    cap.release()
    
    if all_centers_y:
        sorted_y = sorted(all_centers_y)
        p5 = sorted_y[max(0, int(len(sorted_y) * 0.05))]
        p95 = sorted_y[min(len(sorted_y)-1, int(len(sorted_y) * 0.95))]
        roi_y1_pct = max(0.05, p5 - 0.10)
        roi_y2_pct = min(0.95, p95 + 0.10)
        avg_conf = sum(all_confs) / len(all_confs)
        learned_conf = max(0.25, min(0.55, avg_conf * 0.85))
    else:
        roi_y1_pct = 0.15
        roi_y2_pct = 0.85
        learned_conf = 0.35
        
    avg_hen_count = int(sum(hen_counts_per_frame) / len(hen_counts_per_frame)) if hen_counts_per_frame else 0
    
    global reference_settings
    reference_settings.update({
        'roi_y1_pct': roi_y1_pct,
        'roi_y2_pct': roi_y2_pct,
        'conf_threshold': learned_conf,
        'avg_hen_count': avg_hen_count
    })
    return True

@app.route('/upload_reference', methods=['POST'])
def upload_reference():
    file = request.files.get('video') or request.files.get('file')
    if not file:
        return jsonify({"success": False, "error": "No file uploaded"}), 400
    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)
    
    global reference_settings
    try:
        # Analyze it for parameters synchronously (should be relatively fast for small sample)
        analyze_reference_video(filepath)
        reference_settings['reference_video'] = filename
        
        output_filename = filename.replace(".mp4", "_output.mp4").replace(".MP4", "_output.mp4")
        if "_output" not in output_filename:
            output_filename += "_output.mp4"
            
        def background_process_reference():
            try:
                import sys
                if os.path.abspath('backend') not in sys.path:
                    sys.path.append(os.path.abspath('backend'))
                from app.ai.tracking import process_video
                
                # Process the video; this creates filepath_output.mp4
                process_video(filepath)
            except Exception as e:
                import traceback
                traceback.print_exc()
        
        # Run process_video in the background so upload doesn't hang
        threading.Thread(target=background_process_reference).start()
        
        return jsonify({
            "success": True,
            "filename": output_filename,
            "stats": reference_settings,
            "message": "Video uploaded and is processing in the background."
        })
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

@app.route('/upload', methods=['POST'])
@app.route('/api/tracker/upload', methods=['POST'])
def upload():
    file = None
    if 'file' in request.files:
        file = request.files['file']
    elif 'video' in request.files:
        file = request.files['video']
    elif len(request.files) > 0:
        file = next(iter(request.files.values()))

    if not file or not getattr(file, 'filename', None):
        return jsonify({"success": False, "error": "No file uploaded"}), 400

    import re
    raw_name = file.filename or "video.mp4"
    clean_name = re.sub(r'[^a-zA-Z0-9_.-]', '_', os.path.basename(raw_name))
    safe_filename = clean_name or f"video_{int(time.time())}.mp4"
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], safe_filename)
    file.save(filepath)

    import shutil
    for extra_d in ['uploads', 'backend/uploads', '../uploads', os.path.join(os.path.dirname(__file__), 'uploads')]:
        try:
            os.makedirs(extra_d, exist_ok=True)
            d_dest = os.path.join(extra_d, safe_filename)
            if os.path.abspath(d_dest) != os.path.abspath(filepath):
                shutil.copy2(filepath, d_dest)
        except Exception:
            pass

    global current_total_count, current_live_count, active_stream_session_id
    current_total_count = 0
    current_live_count = 0
    active_stream_session_id += 1

    return jsonify({"success": True, "filename": safe_filename})

@app.route('/stream/<filename>')
def serve_video(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

@app.route('/start_stream', methods=['POST'])
def start_stream():
    global active_stream
    data = request.get_json() or {}
    video_source = data.get('video_source', 'camera')
    
    if video_source != 'camera':
        video_source = os.path.join(app.config['UPLOAD_FOLDER'], secure_filename(video_source))
        if not os.path.exists(video_source):
            return jsonify({"success": False, "error": "Video file not found"}), 404
            
    active_stream = video_source
    return jsonify({"success": True, "active_stream": active_stream})

@app.route('/stop_stream', methods=['POST'])
def stop_stream():
    global active_stream
    active_stream = None
    return jsonify({"success": True})

@app.route('/stream_status', methods=['GET'])
def stream_status():
    global active_stream
    return jsonify({"active": active_stream is not None, "source": active_stream})

@app.route('/stream_count', methods=['GET'])
@app.route('/api/tracker/stream_count', methods=['GET'])
def get_stream_count():
    global current_total_count, current_live_count, is_video_streaming
    return jsonify({
        "success": True,
        "count": current_total_count,
        "live_count": current_live_count,
        "is_streaming": is_video_streaming   # False = video finished playing
    })

@app.route('/stream_video', methods=['GET'])
def stream_video_route():
    global active_stream
    if not active_stream:
        return "No active stream", 404
        
    return Response(_sync_generate_frames(active_stream, reference_settings if reference_settings.get('reference_video') else None),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/get_reference_settings', methods=['GET'])
def get_reference_settings():
    """Return the current reference video settings."""
    return jsonify({
        "has_reference": reference_settings.get('reference_video') is not None,
        "avg_hen_count": reference_settings.get('avg_hen_count', 0),
        "roi_y1_pct": round(reference_settings.get('roi_y1_pct', 0.15), 3),
        "roi_y2_pct": round(reference_settings.get('roi_y2_pct', 0.85), 3),
        "conf_threshold": round(reference_settings.get('conf_threshold', 0.40), 3)
    })


@app.route('/check_video/<path:filename>', methods=['GET'])
@app.route('/api/tracker/check_video/<path:filename>', methods=['GET'])
def check_video_route(filename):
    import urllib.parse
    import re
    clean_filename = urllib.parse.unquote(filename).strip()
    sanitized_filename = re.sub(r'[^a-zA-Z0-9_.-]', '_', os.path.basename(clean_filename))
    base_name = os.path.splitext(clean_filename)[0].lower()

    search_dirs = [
        app.config.get('UPLOAD_FOLDER', 'uploads'),
        os.path.abspath(os.path.join(os.path.dirname(__file__), "sample_videos")),
        os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "sample_videos")),
        os.path.abspath(os.path.join(os.path.dirname(__file__), "uploads")),
        os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "uploads")),
        os.path.abspath(os.path.join(os.getcwd(), "sample_videos")),
        os.path.abspath(os.path.join(os.getcwd(), "backend", "sample_videos")),
        os.path.abspath(os.path.join(os.getcwd(), "uploads")),
    ]

    for d in search_dirs:
        if not os.path.exists(d):
            continue
        for fname in [clean_filename, sanitized_filename, f"_opt_{clean_filename}", f"_opt_{sanitized_filename}"]:
            p = os.path.join(d, fname)
            if os.path.isfile(p) and os.path.getsize(p) > 1000:
                return jsonify({"success": True, "exists": True, "filename": fname})

    # Prefix / stem match (e.g. dji_20260911145654)
    dji_prefix = base_name[:18] if base_name.startswith('dji_') and len(base_name) >= 18 else None
    for d in search_dirs:
        if not os.path.exists(d):
            continue
        try:
            for item in os.listdir(d):
                p = os.path.join(d, item)
                if os.path.isfile(p) and os.path.splitext(item)[1].lower() in ['.mp4', '.avi', '.mov', '.mkv']:
                    stem = os.path.splitext(item)[0].lower()
                    if stem == base_name or (dji_prefix and stem.startswith(dji_prefix)):
                        return jsonify({"success": True, "exists": True, "filename": item})
        except Exception:
            pass

    return jsonify({"success": True, "exists": False, "filename": clean_filename})


@app.route('/stream/<filename>')
@app.route('/stream_video/<filename>')
@app.route('/api/tracker/stream_video/<filename>')
def stream_video(filename):
    if filename == 'camera':
        if reference_settings.get('reference_video') is not None:
            return Response(generate_frames_with_ref('camera', reference_settings), mimetype='multipart/x-mixed-replace; boundary=frame')
        return Response(generate_frames('camera'), mimetype='multipart/x-mixed-replace; boundary=frame')
        
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    if not os.path.exists(filepath):
        possible = [
            os.path.join(app.config['UPLOAD_FOLDER'], filename),
            os.path.abspath(os.path.join(os.path.dirname(__file__), "uploads", filename)),
            os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "uploads", filename)),
            os.path.abspath(os.path.join(os.getcwd(), "uploads", filename)),
            os.path.abspath(os.path.join(os.getcwd(), "backend", "uploads", filename)),
            os.path.abspath(os.path.join(os.path.dirname(__file__), "sample_videos", filename)),
            os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "sample_videos", filename)),
            os.path.abspath(os.path.join(os.getcwd(), "sample_videos", filename)),
            os.path.abspath(os.path.join(os.getcwd(), "backend", "sample_videos", filename)),
            filename,
        ]
        found = next((p for p in possible if os.path.exists(p)), None)
        if found:
            filepath = found
        else:
            return "Video not found", 404
    
    # Use reference-tuned streaming if a reference video was previously analyzed
    if reference_settings.get('reference_video') is not None:
        return Response(
            generate_frames_with_ref(filepath, reference_settings),
            mimetype='multipart/x-mixed-replace; boundary=frame'
        )
    
    return Response(generate_frames(filepath), mimetype='multipart/x-mixed-replace; boundary=frame')



import subprocess

processing_status = {}

@app.route('/process_live_video', methods=['POST'])
def process_live_video():
    data = request.get_json() or {}
    filename = data.get('filename')
    if not filename:
        return jsonify({'success': False, 'error': 'No filename provided'})
        
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], secure_filename(filename))
    if not os.path.exists(filepath):
        return jsonify({'success': False, 'error': 'File not found'})
        
    processing_status[filename] = 'processing'
    
    def background_process():
        try:
            import sys
            if os.path.abspath('backend') not in sys.path:
                sys.path.append(os.path.abspath('backend'))
            from app.ai.tracking import process_video
            
            process_video(filepath)
            
            output_filename = filename.replace('.mp4', '_output.webm').replace('.MP4', '_output.webm')
            if '_output' not in output_filename:
                 output_filename += '_output.webm'
                 
            processing_status[filename] = {'status': 'done', 'url': '/download/' + output_filename}
        except Exception as e:
            import traceback
            traceback.print_exc()
            processing_status[filename] = {'status': 'error', 'error': str(e)}

    threading.Thread(target=background_process).start()
    return jsonify({'success': True, 'status': 'processing'})

@app.route('/check_process_status/<filename>', methods=['GET'])
def check_process_status(filename):
    status = processing_status.get(filename)
    if not status:
        return jsonify({'status': 'not_found'})
    if isinstance(status, str):
        return jsonify({'status': status})
    return jsonify(status)

@app.route('/download/<filename>')
def download_video(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

_flask_live_tracker = None

@app.route('/live_frame', methods=['POST'])
@app.route('/api/tracker/live_frame', methods=['POST'])
def flask_live_frame():
    global _flask_live_tracker
    try:
        if 'frame' not in request.files:
            return jsonify({"success": False, "error": "No frame file uploaded"}), 400
        
        file = request.files['frame']
        frame_number = int(request.form.get('frame_number', 0))
        video_time = float(request.form.get('video_time', 0.0))
        
        if _flask_live_tracker is None:
            import sys
            b_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), 'backend'))
            if b_dir not in sys.path:
                sys.path.insert(0, b_dir)
            from app.ai.optical_tracker import OpticalHenTracker
            _flask_live_tracker = OpticalHenTracker(MODEL_PATH)
            
        raw = file.read()
        np_arr = np.frombuffer(raw, np.uint8)
        img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if img is None:
            return jsonify({"success": False, "error": "Cannot decode frame"}), 400
            
        res = _flask_live_tracker.process_live_frame(img, frame_number, video_time)
        return jsonify(res)
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

@app.route('/reset', methods=['POST'])
@app.route('/api/tracker/reset', methods=['POST'])
def flask_reset():
    global _flask_live_tracker, current_total_count, current_live_count, is_video_streaming
    current_total_count = 0
    current_live_count = 0
    is_video_streaming = True   # Reset to streaming state for next video
    if _flask_live_tracker is not None:
        _flask_live_tracker.reset_state()
    return jsonify({"success": True})

if __name__ == '__main__':
    import socket
    target_port = int(os.environ.get('PORT', 5000))
    if target_port == 5000:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        if s.connect_ex(('127.0.0.1', 5000)) == 0:
            target_port = 5001
        s.close()
    print(f"Starting GioTag Flask AI Tracking Server on port {target_port}...")
    app.run(host='0.0.0.0', port=target_port, debug=False)


