import time
import math
import threading
import cv2
import numpy as np

from app.ai.comb_detector import extract_combs, compute_iou, check_comb_overlap, is_same_comb_lobe
from app.ai.world_reid import (
    estimate_background_pan,
    comb_red_evidence,
    snapshot_neighbor_anchors,
    WorldLocationRegistry,
)


class OpticalHenTracker:
    """
    Live camera hen-comb tracker aligned with the uploaded-video pipeline (flask_app.py):
    - Standardized 640px working frame geometry
    - Multi-point Lucas-Kanade optical flow pan compensation across hens, tentative tracks, and Re-ID memory
    - Persistent session-wide world-location + neighbor-anchor Re-ID (zero re-counting after hide/pan-back)
    - Biological HSV + Hybrid Crimson Comb Rescue fallback once poultry is confirmed
    - Deferred render-time sequential numbering 1..n (zero gaps)
    """

    def __init__(self, model_path=None):
        self.MODEL_PATH = model_path

        try:
            import os, sys
            _b_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
            if _b_dir not in sys.path:
                sys.path.insert(0, _b_dir)
            import flask_app
            self.model = flask_app.get_tracking_model()
        except Exception:
            self.model = None

        if self.model is None:
            from app.ai.shared_model import get_shared_model
            self.model = get_shared_model(model_path)

        self.state_lock = threading.RLock()
        self.ai_lock = threading.Lock()
        self.ai_cond = threading.Condition(self.ai_lock)
        self.generation_id = 0
        self.ai_worker_started = False
        self.ai_pending_job = None
        self.ai_busy = False
        self.ai_results = None
        self.last_bg_infer_ms = 0.0
        self.reset_state()
        self._start_ai_worker()

    def _start_ai_worker(self):
        with self.ai_lock:
            if self.ai_worker_started:
                return
            self.ai_worker_started = True
            t = threading.Thread(target=self._ai_worker_loop, daemon=True)
            t.start()

    def _ai_worker_loop(self):
        while True:
            with self.ai_lock:
                while self.ai_pending_job is None:
                    self.ai_cond.wait(timeout=1.0)
                job = self.ai_pending_job
                self.ai_pending_job = None
                self.ai_busy = True

            gen_id, req_fidx, req_pan_x, req_pan_y, ai_frame_in, req_fw, req_fh, req_poultry = job
            t_ai = time.time()
            fresh_res = None
            try:
                fresh_res = extract_combs(
                    ai_frame_in,
                    self.model,
                    conf_thresh=0.045,
                    imgsz=416,
                    target_w=req_fw,
                    target_h=req_fh,
                    allow_rescue_fallback=req_poultry,
                )
            except Exception as e:
                print(f"[TRACKER] Async AI worker error: {e}")
            infer_ms = (time.time() - t_ai) * 1000.0

            with self.ai_lock:
                if gen_id == self.generation_id and fresh_res is not None:
                    self.ai_results = (gen_id, req_fidx, req_pan_x, req_pan_y, req_fw, req_fh, fresh_res, infer_ms)
                if self.ai_pending_job is None:
                    self.ai_busy = False

    def reset_state(self):
        with self.state_lock:
            with self.ai_lock:
                self.generation_id += 1
                self.ai_pending_job = None
                self.ai_results = None
            self.hens = {}
            self.tentative_hens = {}
            self.retired_hens = {}
            self.world_reid = WorldLocationRegistry(max_entries=500)
            self.next_hen_number = 1
            self.next_display_id = 1
            self.next_tentative_id = 1
            self.max_total_hens = 0
            self.latest_detections = []
            self.latest_frame_number = 0
            self.latest_video_time = 0.0
            self.total_inference_count = 0
            self.poultry_confirmed = False
            self.first_sync_done = False
            self.pan_history = {}
            self.last_bg_infer_ms = 0.0
            self.prev_gray = None
            self.prev_size = None
            self.cum_pan_x = 0.0
            self.cum_pan_y = 0.0
            self.pan_pts = None
            self.ai_pan_dx = 0.0
            self.ai_pan_dy = 0.0
            self.ai_fps = 30.0

    def process_live_frame(self, frame, frame_number, video_time, async_mode: bool = False):
        t0 = time.time()
        in_h, in_w = frame.shape[:2]
        if in_w <= 0 or in_h <= 0:
            return {"success": False, "error": "Invalid frame dimensions"}

        # Standardized 640px coordinate space for tracking while preserving crisp <=960px input for AI comb detection
        max_dim = max(in_w, in_h)
        if max_dim != 640:
            scale = 640.0 / float(max_dim)
            fw = max(160, int(round(in_w * scale)) // 2 * 2)
            fh = max(160, int(round(in_h * scale)) // 2 * 2)
            display = cv2.resize(frame, (fw, fh), interpolation=cv2.INTER_LINEAR)
        else:
            fw, fh = in_w, in_h
            display = frame

        ai_frame_in = frame
        if max_dim > 960:
            ai_s = 960.0 / float(max_dim)
            ai_frame_in = cv2.resize(
                frame,
                (max(160, int(round(in_w * ai_s)) // 2 * 2), max(160, int(round(in_h * ai_s)) // 2 * 2)),
                interpolation=cv2.INTER_LINEAR,
            )

        gray = cv2.cvtColor(display, cv2.COLOR_BGR2GRAY)

        ZONE_X1 = int(0.01 * fw)
        ZONE_Y1 = int(0.04 * fh)
        ZONE_X2 = int(0.99 * fw)
        ZONE_Y2 = int(0.96 * fh)

        def is_in_zone(cx, cy):
            return ZONE_X1 <= cx <= ZONE_X2 and ZONE_Y1 <= cy <= ZONE_Y2

        with self.state_lock:
            self.latest_frame_number = frame_number
            self.latest_video_time = video_time
            self.total_inference_count += 1
            f_idx = self.total_inference_count

            # 1. Global camera pan & Lucas-Kanade Optical Flow propagation with live-camera pan tolerance
            cam_dx, cam_dy = 0.0, 0.0
            valid_pan = False
            if self.prev_gray is not None and self.prev_size == (fw, fh):
                cam_dx, cam_dy, valid_pan, self.pan_pts = estimate_background_pan(
                    self.prev_gray, gray, self.pan_pts, max_shift=150.0, win_size=27, max_level=4
                )
                if valid_pan:
                    self.cum_pan_x += cam_dx
                    self.cum_pan_y += cam_dy
                    self.ai_pan_dx += cam_dx
                    self.ai_pan_dy += cam_dy

                active_ids = [hid for hid, h in self.hens.items() if h["lost"] <= 15]
                tent_ids = list(self.tentative_hens.keys())
                hen_shifts = {hid: [] for hid in active_ids}
                tent_shifts = {tid: [] for tid in tent_ids}
                pts_in = []
                pt_map = []

                for hid in active_ids:
                    cx, cy = self.hens[hid]["center"]
                    bw_box = self.hens[hid]["box"][2] - self.hens[hid]["box"][0]
                    bh = self.hens[hid]["box"][3] - self.hens[hid]["box"][1]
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
                    tcx, tcy = self.tentative_hens[tid]["center"]
                    pts_in.append([[tcx, tcy]])
                    pt_map.append(("tent", tid))

                if pts_in and float(np.std(gray)) >= 12.0 and float(np.std(self.prev_gray)) >= 12.0:
                    pts_in_arr = np.array(pts_in, dtype=np.float32)
                    pts_out, status, _ = cv2.calcOpticalFlowPyrLK(
                        self.prev_gray,
                        gray,
                        pts_in_arr,
                        None,
                        winSize=(27, 27),
                        maxLevel=4,
                        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 15, 0.03),
                    )
                    for i, (kind, key_id) in enumerate(pt_map):
                        if status[i][0] == 1:
                            dx = float(pts_out[i][0][0] - pts_in_arr[i][0][0])
                            dy = float(pts_out[i][0][1] - pts_in_arr[i][0][1])
                            if abs(dx) <= 150.0 and abs(dy) <= 120.0:
                                if kind == "hen":
                                    hen_shifts[key_id].append((dx, dy))
                                else:
                                    tent_shifts[key_id].append((dx, dy))

                pan_mag = math.hypot(cam_dx, cam_dy)
                for hid, shifts in hen_shifts.items():
                    if shifts and valid_pan:
                        mdx = float(np.median([s[0] for s in shifts]))
                        mdy = float(np.median([s[1] for s in shifts]))
                        if pan_mag >= 0.4 and math.hypot(mdx - cam_dx, mdy - cam_dy) > max(3.8, pan_mag * 0.65):
                            mdx, mdy = cam_dx, cam_dy
                    elif valid_pan and (abs(cam_dx) > 0.1 or abs(cam_dy) > 0.1):
                        mdx, mdy = cam_dx, cam_dy
                    else:
                        continue
                    b = self.hens[hid]["box"]
                    new_box = [b[0] + mdx, b[1] + mdy, b[2] + mdx, b[3] + mdy]
                    ncx = (new_box[0] + new_box[2]) / 2.0
                    ncy = (new_box[1] + new_box[3]) / 2.0
                    # Prevent unconfirmed LK points from walking across hens/tiers
                    awx = self.hens[hid].get("ai_wx")
                    awy = self.hens[hid].get("ai_wy")
                    if awx is not None and awy is not None:
                        ref_x = awx + self.cum_pan_x
                        ref_y = awy + self.cum_pan_y
                        wdrift = math.hypot(ncx - ref_x, ncy - ref_y)
                        if wdrift > 46.0:
                            s_clamp = 46.0 / wdrift
                            cl_cx = ref_x + (ncx - ref_x) * s_clamp
                            cl_cy = ref_y + (ncy - ref_y) * s_clamp
                            hw_b = (new_box[2] - new_box[0]) / 2.0
                            hh_b = (new_box[3] - new_box[1]) / 2.0
                            new_box = [cl_cx - hw_b, cl_cy - hh_b, cl_cx + hw_b, cl_cy + hh_b]
                            ncx, ncy = cl_cx, cl_cy
                    self.hens[hid]["box"] = new_box
                    self.hens[hid]["center"] = (ncx, ncy)

                for tid, shifts in tent_shifts.items():
                    if shifts and valid_pan:
                        mdx, mdy = shifts[0]
                        if pan_mag >= 0.4 and math.hypot(mdx - cam_dx, mdy - cam_dy) > max(3.8, pan_mag * 0.65):
                            mdx, mdy = cam_dx, cam_dy
                    elif valid_pan and (abs(cam_dx) > 0.1 or abs(cam_dy) > 0.1):
                        mdx, mdy = cam_dx, cam_dy
                    else:
                        continue
                    tb = self.tentative_hens[tid]["box"]
                    self.tentative_hens[tid]["box"] = [tb[0] + mdx, tb[1] + mdy, tb[2] + mdx, tb[3] + mdy]
                    self.tentative_hens[tid]["center"] = (
                        (self.tentative_hens[tid]["box"][0] + self.tentative_hens[tid]["box"][2]) / 2.0,
                        (self.tentative_hens[tid]["box"][1] + self.tentative_hens[tid]["box"][3]) / 2.0,
                    )

                if valid_pan and (abs(cam_dx) > 0.1 or abs(cam_dy) > 0.1):
                    for hid, h_info in self.hens.items():
                        if hid not in hen_shifts:
                            hb = h_info["box"]
                            h_info["box"] = [hb[0] + cam_dx, hb[1] + cam_dy, hb[2] + cam_dx, hb[3] + cam_dy]
                            h_info["center"] = (
                                (h_info["box"][0] + h_info["box"][2]) / 2.0,
                                (h_info["box"][1] + h_info["box"][3]) / 2.0,
                            )

            self.prev_gray = gray
            self.prev_size = (fw, fh)
            self.pan_history[f_idx] = (self.cum_pan_x, self.cum_pan_y)
            if len(self.pan_history) > 240:
                cutoff = f_idx - 240
                for old_k in [k for k in self.pan_history if k < cutoff]:
                    del self.pan_history[old_k]

            # 2. High-precision comb extractor (async non-blocking in realtime live camera, sync on frame 1 or sync=1)
            fresh = None
            if not async_mode or not self.first_sync_done:
                t_ai = time.time()
                fresh = extract_combs(
                    ai_frame_in,
                    self.model,
                    conf_thresh=0.045,
                    imgsz=416,
                    target_w=fw,
                    target_h=fh,
                    allow_rescue_fallback=self.poultry_confirmed,
                )
                self.last_bg_infer_ms = (time.time() - t_ai) * 1000.0
                self.first_sync_done = True
            else:
                with self.ai_lock:
                    res_pkt = self.ai_results
                    if res_pkt is not None:
                        self.ai_results = None
                        r_gen, r_fidx, r_px, r_py, r_fw, r_fh, r_fresh, r_ms = res_pkt
                        if r_gen == self.generation_id and r_fw == fw and r_fh == fh:
                            ref_px, ref_py = self.pan_history.get(r_fidx, (r_px, r_py))
                            lag_dx = self.cum_pan_x - ref_px
                            lag_dy = self.cum_pan_y - ref_py
                            if abs(lag_dx) > 0.05 or abs(lag_dy) > 0.05:
                                adjusted = []
                                for d in r_fresh:
                                    d_copy = dict(d)
                                    db = d["box"]
                                    dc = d["center"]
                                    d_copy["box"] = [db[0] + lag_dx, db[1] + lag_dy, db[2] + lag_dx, db[3] + lag_dy]
                                    d_copy["center"] = (dc[0] + lag_dx, dc[1] + lag_dy)
                                    adjusted.append(d_copy)
                                fresh = adjusted
                            else:
                                fresh = r_fresh
                            self.last_bg_infer_ms = r_ms
                    if not self.ai_busy and self.ai_pending_job is None:
                        self.ai_pending_job = (
                            self.generation_id,
                            f_idx,
                            self.cum_pan_x,
                            self.cum_pan_y,
                            ai_frame_in.copy(),
                            fw,
                            fh,
                            self.poultry_confirmed,
                        )
                        self.ai_cond.notify()

            if fresh is None:
                return self._finalize_and_render(f_idx, fw, fh, video_time, t0, refresh_anchors=False)

            if any(float(d.get("conf", 0.0)) != 0.55 for d in fresh):
                self.poultry_confirmed = True

            # Instant Frame 0 seeding when tracker starts cleanly (deferred display_id at render step -> zero gaps)
            pan_step_mag = math.hypot(self.ai_pan_dx, self.ai_pan_dy)
            if self.next_hen_number == 1 and not self.hens and not self.world_reid.archived and fresh:
                init_in_zone = [
                    d for d in fresh
                    if is_in_zone(d["center"][0], d["center"][1])
                    and (4 <= d["center"][0] <= fw - 4 and 4 <= d["center"][1] <= fh - 4)
                ]
                dedup_init = []
                for d in init_in_zone:
                    c1, b1 = d["center"], d["box"]
                    dup = False
                    for ex in dedup_init:
                        c2, b2 = ex["center"], ex["box"]
                        if check_comb_overlap(b1, b2, c1, c2) or is_same_comb_lobe(c1, c2, d.get("comb_px", 0), ex.get("comb_px", 0), both_yolo=True):
                            dup = True
                            break
                    if not dup:
                        dedup_init.append(d)
                if fw < fh:
                    dedup_init.sort(key=lambda d: d["center"][1])
                else:
                    dedup_init.sort(key=lambda d: d["center"][0])
                for d in dedup_init:
                    hid = self.next_hen_number
                    self.next_hen_number += 1
                    dcx, dcy = d["center"]
                    self.hens[hid] = {
                        "box": list(d["box"]),
                        "center": (dcx, dcy),
                        "lost": 0,
                        "last_seen_fidx": f_idx,
                        "hits": 3,
                        "comb_px": int(d.get("comb_px", 0)),
                        "conf": float(d.get("conf", 0.85)),
                        "display_id": None,
                        "ai_wx": dcx - self.cum_pan_x,
                        "ai_wy": dcy - self.cum_pan_y,
                        "ai_last_cx": dcx,
                        "ai_last_cy": dcy,
                        "ai_last_pan_x": self.cum_pan_x,
                        "ai_last_pan_y": self.cum_pan_y,
                        "render_suppressed": False,
                        "anchors": [],
                    }
            else:
                # Stage 1: Match candidates against active hens with pan-adaptive & world-anchored matching
                matched_dets = set()
                used_hens = set()
                cands = []
                stage1_dist = min(115.0, 50.0 + pan_step_mag * 0.55)
                stage1_wide = min(130.0, 62.0 + pan_step_mag * 0.65)

                for d_idx, d in enumerate(fresh):
                    dcx, dcy = d["center"]
                    for hid, h in self.hens.items():
                        if h["lost"] > 15:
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
                    ob = self.hens[hid]["box"]
                    self.hens[hid]["box"] = [
                        0.85 * nb[0] + 0.15 * ob[0],
                        0.85 * nb[1] + 0.15 * ob[1],
                        0.85 * nb[2] + 0.15 * ob[2],
                        0.85 * nb[3] + 0.15 * ob[3],
                    ]
                    ncx = (self.hens[hid]["box"][0] + self.hens[hid]["box"][2]) / 2.0
                    ncy = (self.hens[hid]["box"][1] + self.hens[hid]["box"][3]) / 2.0
                    self.hens[hid]["center"] = (ncx, ncy)
                    self.hens[hid]["lost"] = 0
                    self.hens[hid]["render_suppressed"] = False
                    self.hens[hid]["last_seen_fidx"] = f_idx
                    self.hens[hid]["hits"] = self.hens[hid].get("hits", 0) + 1
                    self.hens[hid]["conf"] = float(d.get("conf", self.hens[hid].get("conf", 0.85)))
                    self.hens[hid]["ai_wx"] = d["center"][0] - self.cum_pan_x
                    self.hens[hid]["ai_wy"] = d["center"][1] - self.cum_pan_y
                    self.hens[hid]["ai_last_cx"] = float(d["center"][0])
                    self.hens[hid]["ai_last_cy"] = float(d["center"][1])
                    self.hens[hid]["ai_last_pan_x"] = self.cum_pan_x
                    self.hens[hid]["ai_last_pan_y"] = self.cum_pan_y
                    if int(d.get("comb_px", 0)) > int(self.hens[hid].get("comb_px", 0)):
                        self.hens[hid]["comb_px"] = int(d.get("comb_px", 0))
                    self.world_reid.pop_by_display_id(self.hens[hid].get("display_id"))

                for hid in self.hens:
                    if hid not in used_hens:
                        self.hens[hid]["lost"] += 1
                        # Check whether LK box drifted off red comb onto feathers/wire
                        if self.hens[hid]["lost"] >= 2:
                            red_px, _ = comb_red_evidence(display, self.hens[hid]["box"], expand_px=8)
                            if red_px < 10:
                                self.hens[hid]["render_suppressed"] = True
                                self.hens[hid]["lost"] += 2

                # Stage 2: Re-attach local active hens, Re-ID via persistent WorldLocationRegistry, then tentative/new
                updated_tentative = set()
                fresh_indices = list(range(len(fresh)))
                if fw < fh:
                    fresh_indices.sort(key=lambda idx: fresh[idx]["center"][1])
                else:
                    fresh_indices.sort(key=lambda idx: fresh[idx]["center"][0])

                reid_candidate_indices = []
                for d_idx in fresh_indices:
                    if d_idx in matched_dets:
                        continue
                    d = fresh[d_idx]
                    dcx, dcy = d["center"]
                    det_conf = float(d.get("conf", 0.0))
                    det_px = int(d.get("comb_px", 0))
                    if not is_in_zone(dcx, dcy):
                        continue
                    border_x = 4 if (det_conf >= 0.20 and det_px >= 900) else 7
                    border_y = 5 if (det_conf >= 0.20 and det_px >= 900) else 9
                    if not (border_x <= dcx <= fw - border_x and border_y <= dcy <= fh - border_y):
                        continue

                    matched_existing = None
                    best_unmatched_dist = 1e9
                    for hid, h in self.hens.items():
                        if h["lost"] <= 15:
                            dx = abs(dcx - h["center"][0])
                            dy = abs(dcy - h["center"][1])
                            same_lobe = is_same_comb_lobe(d["center"], h["center"], det_px, h.get("comb_px", 0), both_yolo=False)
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
                        self.hens[matched_existing]["box"] = list(d["box"])
                        self.hens[matched_existing]["center"] = tuple(d["center"])
                        self.hens[matched_existing]["lost"] = 0
                        self.hens[matched_existing]["render_suppressed"] = False
                        self.hens[matched_existing]["last_seen_fidx"] = f_idx
                        self.hens[matched_existing]["hits"] = self.hens[matched_existing].get("hits", 0) + 1
                        self.hens[matched_existing]["conf"] = float(d.get("conf", self.hens[matched_existing].get("conf", 0.85)))
                        self.hens[matched_existing]["ai_wx"] = dcx - self.cum_pan_x
                        self.hens[matched_existing]["ai_wy"] = dcy - self.cum_pan_y
                        self.hens[matched_existing]["ai_last_cx"] = float(dcx)
                        self.hens[matched_existing]["ai_last_cy"] = float(dcy)
                        self.hens[matched_existing]["ai_last_pan_x"] = self.cum_pan_x
                        self.hens[matched_existing]["ai_last_pan_y"] = self.cum_pan_y
                        if det_px > int(self.hens[matched_existing].get("comb_px", 0)):
                            self.hens[matched_existing]["comb_px"] = det_px
                        self.world_reid.pop_by_display_id(self.hens[matched_existing].get("display_id"))
                        continue

                    is_body = any(
                        (abs(dcx - h["center"][0]) <= 12.0 and 6.0 <= (dcy - h["center"][1]) <= 16.0 and det_px < 2)
                        for h in self.hens.values() if h["lost"] <= 20
                    )
                    if is_body:
                        continue

                    reid_candidate_indices.append(d_idx)

                # Persistent World-Location + Neighbor-Anchor Re-ID for hens that hid or exited and came back!
                reclaimed_pairs = self.world_reid.match_detections(
                    reid_candidate_indices, fresh, self.hens, self.cum_pan_x, self.cum_pan_y, fw, fh
                )
                reclaimed_det_set = set()
                for d_idx, rec in reclaimed_pairs:
                    reclaimed_det_set.add(d_idx)
                    d = fresh[d_idx]
                    dcx, dcy = d["center"]
                    hid = rec["hid"]
                    self.hens[hid] = {
                        "box": list(d["box"]),
                        "center": (dcx, dcy),
                        "lost": 0,
                        "last_seen_fidx": f_idx,
                        "hits": max(3, int(rec.get("hits", 2))),
                        "comb_px": max(int(d.get("comb_px", 0)), int(rec.get("comb_px", 0))),
                        "conf": float(d.get("conf", 0.85)),
                        "display_id": rec["display_id"],
                        "ai_wx": dcx - self.cum_pan_x,
                        "ai_wy": dcy - self.cum_pan_y,
                        "ai_last_cx": float(dcx),
                        "ai_last_cy": float(dcy),
                        "ai_last_pan_x": self.cum_pan_x,
                        "ai_last_pan_y": self.cum_pan_y,
                        "render_suppressed": False,
                        "anchors": rec.get("anchors", []),
                    }

                tent_rad = min(125.0, 46.0 + pan_step_mag * 0.65)
                for d_idx in reid_candidate_indices:
                    if d_idx in reclaimed_det_set:
                        continue
                    d = fresh[d_idx]
                    dcx, dcy = d["center"]
                    det_conf = float(d.get("conf", 0.0))
                    det_px = int(d.get("comb_px", 0))
                    in_interior = (12 <= dcx <= fw - 12 and 10 <= dcy <= fh - 10)
                    is_strong_comb = (
                        (det_conf != 0.55 and (
                            (det_conf >= 0.45 and det_px >= 650)
                            or (det_conf >= 0.26 and det_px >= 400 and in_interior)
                            or (
                                async_mode
                                and det_conf >= 0.22
                                and det_px >= 200
                                and in_interior
                                and comb_red_evidence(display, d["box"], expand_px=4)[0] >= 10
                            )
                        ))
                        or (det_conf == 0.55 and self.poultry_confirmed and det_px >= 850 and in_interior)
                    )

                    if is_strong_comb:
                        hid_new = self.next_hen_number
                        self.next_hen_number += 1
                        self.hens[hid_new] = {
                            "box": list(d["box"]),
                            "center": (dcx, dcy),
                            "lost": 0,
                            "last_seen_fidx": f_idx,
                            "hits": 2,
                            "comb_px": det_px,
                            "conf": det_conf,
                            "display_id": None,
                            "ai_wx": dcx - self.cum_pan_x,
                            "ai_wy": dcy - self.cum_pan_y,
                            "ai_last_cx": float(dcx),
                            "ai_last_cy": float(dcy),
                            "ai_last_pan_x": self.cum_pan_x,
                            "ai_last_pan_y": self.cum_pan_y,
                            "render_suppressed": False,
                            "anchors": [],
                        }
                        continue

                    best_tid = None
                    best_tdist = tent_rad
                    for tid, tdata in self.tentative_hens.items():
                        tdist = math.hypot(dcx - tdata["center"][0], dcy - tdata["center"][1])
                        if tdist < best_tdist:
                            best_tdist = tdist
                            best_tid = tid

                    if best_tid is not None:
                        updated_tentative.add(best_tid)
                        t = self.tentative_hens[best_tid]
                        t["hits"] += 1
                        t["lost"] = 0
                        t["center"] = tuple(d["center"])
                        t["box"] = list(d["box"])
                        t["conf"] = det_conf
                        if t["hits"] >= 2:
                            hid_new = self.next_hen_number
                            self.next_hen_number += 1
                            self.hens[hid_new] = {
                                "box": list(d["box"]),
                                "center": (dcx, dcy),
                                "lost": 0,
                                "last_seen_fidx": f_idx,
                                "hits": t["hits"],
                                "comb_px": det_px,
                                "conf": det_conf,
                                "display_id": None,
                                "ai_wx": dcx - self.cum_pan_x,
                                "ai_wy": dcy - self.cum_pan_y,
                                "ai_last_cx": float(dcx),
                                "ai_last_cy": float(dcy),
                                "ai_last_pan_x": self.cum_pan_x,
                                "ai_last_pan_y": self.cum_pan_y,
                                "render_suppressed": False,
                                "anchors": [],
                            }
                            del self.tentative_hens[best_tid]
                    else:
                        tid = self.next_tentative_id
                        self.next_tentative_id += 1
                        self.tentative_hens[tid] = {
                            "box": list(d["box"]),
                            "center": tuple(d["center"]),
                            "lost": 0,
                            "hits": 1,
                            "conf": det_conf,
                        }
                        updated_tentative.add(tid)

                for tid in list(self.tentative_hens.keys()):
                    if tid not in updated_tentative:
                        self.tentative_hens[tid]["lost"] += 1
                        if self.tentative_hens[tid]["lost"] >= 2:
                            del self.tentative_hens[tid]

            if fresh is not None:
                self.ai_pan_dx = 0.0
                self.ai_pan_dy = 0.0

            return self._finalize_and_render(f_idx, fw, fh, video_time, t0, refresh_anchors=(fresh is not None))

    def _finalize_and_render(self, f_idx, fw, fh, video_time, t0, refresh_anchors=True):
        with self.state_lock:
            # Refresh neighbor anchors on fresh active hens for drift-free future Re-ID
            if refresh_anchors:
                for hid, h in self.hens.items():
                    if h.get("display_id") is not None and h["lost"] <= 1:
                        h["anchors"] = snapshot_neighbor_anchors(
                            hid, h["center"][0], h["center"][1], self.hens
                        )

            # 3. Persistent Whole-Session Retirement (never forget numbered hens on exit or long occlusion)
            for hid in list(self.hens.keys()):
                b = self.hens[hid]["box"]
                cx, cy = self.hens[hid]["center"]
                exited_screen = (
                    cx < 2 or cx > fw - 2 or cy < 2 or cy > fh - 2
                    or b[2] < 2 or b[0] > fw - 2 or b[3] < 2 or b[1] > fh - 2
                )
                lost_too_long = self.hens[hid]["lost"] > 12
                if exited_screen or lost_too_long:
                    if self.hens[hid].get("display_id") is not None:
                        self.world_reid.archive(
                            hid,
                            self.hens[hid],
                            self.cum_pan_x,
                            self.cum_pan_y,
                            f_idx,
                            self.hens,
                            reason="exited" if exited_screen else "lost",
                        )
                    del self.hens[hid]

            # 4. Spatial deduplication before rendering
            candidate_hens = [
                hid for hid, h in self.hens.items()
                if not h.get("render_suppressed", False)
                and (h["lost"] <= 1 or (h.get("hits", 0) >= 2 and h["lost"] <= 3))
                and (4 <= h["center"][0] <= fw - 4 and 4 <= h["center"][1] <= fh - 4)
                and (min(fw - 1, int(h["box"][2])) - max(0, int(h["box"][0])) >= 4)
                and (min(fh - 1, int(h["box"][3])) - max(0, int(h["box"][1])) >= 4)
            ]
            candidate_hens.sort(key=lambda hid: (
                0 if self.hens[hid].get("display_id") is not None else 1,
                self.hens[hid]["lost"],
                -self.hens[hid].get("hits", 0),
                self.hens[hid]["center"][1],
            ))

            render_hens = []
            for hid in candidate_hens:
                b1 = self.hens[hid]["box"]
                c1 = self.hens[hid]["center"]
                overlap = False
                for r_hid in render_hens:
                    b2 = self.hens[r_hid]["box"]
                    c2 = self.hens[r_hid]["center"]
                    if check_comb_overlap(b1, b2, c1, c2) or is_same_comb_lobe(c1, c2, self.hens[hid].get("comb_px", 0), self.hens[r_hid].get("comb_px", 0), both_yolo=False):
                        overlap = True
                        break
                if not overlap:
                    render_hens.append(hid)

            # Filter geometrically renderable boxes BEFORE allocating new sequential display IDs
            drawable_hens = []
            for hid in render_hens:
                b = self.hens[hid]["box"]
                x1 = int(max(0, min(fw - 1, b[0])))
                y1 = int(max(0, min(fh - 1, b[1])))
                x2 = int(max(0, min(fw - 1, b[2])))
                y2 = int(max(0, min(fh - 1, b[3])))
                if x2 - x1 >= 4 and y2 - y1 >= 4:
                    drawable_hens.append(hid)

            # Assign continuous sequential display numbers 1, 2, 3...n strictly when rendered
            new_render_hids = [hid for hid in drawable_hens if self.hens[hid].get("display_id") is None]
            if new_render_hids:
                if fw < fh:
                    new_render_hids.sort(key=lambda hid: self.hens[hid]["center"][1])
                else:
                    new_render_hids.sort(key=lambda hid: self.hens[hid]["center"][0])
                for hid in new_render_hids:
                    self.hens[hid]["display_id"] = self.next_display_id
                    self.next_display_id += 1
                for hid in new_render_hids:
                    self.hens[hid]["anchors"] = snapshot_neighbor_anchors(
                        hid, self.hens[hid]["center"][0], self.hens[hid]["center"][1], self.hens
                    )

            self.max_total_hens = max(self.max_total_hens, self.next_display_id - 1)
            drawable_hens.sort(key=lambda hid: self.hens[hid].get("display_id") or hid)

            out_detections = []
            for hid in drawable_hens:
                d = self.hens[hid]
                b = d["box"]
                x1 = int(max(0, min(fw - 1, b[0])))
                y1 = int(max(0, min(fh - 1, b[1])))
                x2 = int(max(0, min(fw - 1, b[2])))
                y2 = int(max(0, min(fh - 1, b[3])))
                disp_num = int(d.get("display_id") or hid)
                out_detections.append({
                    "hen_number": disp_num,
                    "track_id": disp_num,
                    "box": [x1, y1, x2, y2],
                    "confidence": float(round(d.get("conf", 0.85), 2)),
                    "predicted": False,
                })

            self.latest_detections = out_detections
            dt = time.time() - t0
            fps = 1.0 / max(0.001, dt)
            self.ai_fps = fps

            return {
                "success": True,
                "busy": False,
                "video_time": video_time,
                "frame_width": fw,
                "frame_height": fh,
                "detections": out_detections,
                "total_hens": self.max_total_hens,
                "visible_hens": len(out_detections),
                "ai_frames": self.total_inference_count,
                "ai_fps": round(fps, 1),
                "bg_ai_ms": round(self.last_bg_infer_ms, 1),
                "annotated_frame": None,
            }
