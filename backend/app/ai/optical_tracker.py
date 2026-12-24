import time
import math
import threading
import cv2
import numpy as np

from app.ai.comb_detector import extract_combs, compute_iou, check_comb_overlap


class OpticalHenTracker:
    """
    Live camera hen-comb tracker aligned with the uploaded-video pipeline (flask_app.py):
    - Standardized 640px working frame geometry
    - Multi-point Lucas-Kanade optical flow pan compensation across hens, tentative tracks, and Re-ID memory
    - Biological HSV + Hybrid Crimson Comb Rescue fallback once poultry is confirmed
    - Adaptive comb-span matching, anti-reboxing, strong-comb promotion, and retired_hens Re-ID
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
        self.reset_state()

    def reset_state(self):
        with self.state_lock:
            self.hens = {}
            self.tentative_hens = {}
            self.retired_hens = {}
            self.next_hen_number = 1
            self.next_display_id = 1
            self.next_tentative_id = 1
            self.max_total_hens = 0
            self.latest_detections = []
            self.latest_frame_number = 0
            self.latest_video_time = 0.0
            self.total_inference_count = 0
            self.poultry_confirmed = False
            self.prev_gray = None
            self.prev_size = None
            self.ai_fps = 30.0

    def process_live_frame(self, frame, frame_number, video_time):
        t0 = time.time()
        in_h, in_w = frame.shape[:2]
        if in_w <= 0 or in_h <= 0:
            return {"success": False, "error": "Invalid frame dimensions"}

        # Match uploaded-video normalized coordinate space (max dimension = 640px)
        max_dim = max(in_w, in_h)
        if max_dim != 640:
            scale = 640.0 / float(max_dim)
            fw = max(160, int(round(in_w * scale)) // 2 * 2)
            fh = max(160, int(round(in_h * scale)) // 2 * 2)
            display = cv2.resize(frame, (fw, fh), interpolation=cv2.INTER_LINEAR)
        else:
            fw, fh = in_w, in_h
            display = frame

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

            # 1. Multi-point Lucas-Kanade Optical Flow pan compensation between live captures
            cam_dx, cam_dy = 0.0, 0.0
            if self.prev_gray is not None and self.prev_size == (fw, fh):
                pan_grid_pts = [
                    [fw * gx, fh * gy]
                    for gy in (0.25, 0.50, 0.75)
                    for gx in (0.20, 0.40, 0.60, 0.80)
                ]
                active_ids = [hid for hid, h in self.hens.items() if h["lost"] <= 35]
                tent_ids = list(self.tentative_hens.keys())
                hen_shifts = {hid: [] for hid in active_ids}
                tent_shifts = {tid: [] for tid in tent_ids}
                pts_in = []
                pt_map = []

                for gx, gy in pan_grid_pts:
                    pts_in.append([[gx, gy]])
                    pt_map.append(("pan", 0))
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

                if pts_in:
                    pts_in_arr = np.array(pts_in, dtype=np.float32)
                    pts_out, status, _ = cv2.calcOpticalFlowPyrLK(
                        self.prev_gray,
                        gray,
                        pts_in_arr,
                        None,
                        winSize=(21, 21),
                        maxLevel=3,
                        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03),
                    )
                    pan_dxs, pan_dys = [], []
                    for i, (kind, key_id) in enumerate(pt_map):
                        if status[i][0] == 1:
                            dx = float(pts_out[i][0][0] - pts_in_arr[i][0][0])
                            dy = float(pts_out[i][0][1] - pts_in_arr[i][0][1])
                            if abs(dx) <= 65.0 and abs(dy) <= 65.0:
                                if kind == "pan":
                                    pan_dxs.append(dx)
                                    pan_dys.append(dy)
                                elif kind == "hen":
                                    hen_shifts[key_id].append((dx, dy))
                                else:
                                    tent_shifts[key_id].append((dx, dy))

                    if pan_dxs:
                        cam_dx = float(np.median(pan_dxs))
                        cam_dy = float(np.median(pan_dys))

                    pan_mag = math.hypot(cam_dx, cam_dy)
                    for hid, shifts in hen_shifts.items():
                        if shifts:
                            mdx = float(np.median([s[0] for s in shifts]))
                            mdy = float(np.median([s[1] for s in shifts]))
                            if pan_mag >= 0.8 and math.hypot(mdx - cam_dx, mdy - cam_dy) > max(4.5, pan_mag * 0.65):
                                mdx, mdy = cam_dx, cam_dy
                        elif abs(cam_dx) > 0.1 or abs(cam_dy) > 0.1:
                            mdx, mdy = cam_dx, cam_dy
                        else:
                            continue
                        b = self.hens[hid]["box"]
                        self.hens[hid]["box"] = [b[0] + mdx, b[1] + mdy, b[2] + mdx, b[3] + mdy]
                        self.hens[hid]["center"] = (
                            (self.hens[hid]["box"][0] + self.hens[hid]["box"][2]) / 2.0,
                            (self.hens[hid]["box"][1] + self.hens[hid]["box"][3]) / 2.0,
                        )

                    for tid, shifts in tent_shifts.items():
                        if shifts:
                            mdx, mdy = shifts[0]
                            if pan_mag >= 0.8 and math.hypot(mdx - cam_dx, mdy - cam_dy) > max(4.5, pan_mag * 0.65):
                                mdx, mdy = cam_dx, cam_dy
                        elif abs(cam_dx) > 0.1 or abs(cam_dy) > 0.1:
                            mdx, mdy = cam_dx, cam_dy
                        else:
                            continue
                        tb = self.tentative_hens[tid]["box"]
                        self.tentative_hens[tid]["box"] = [tb[0] + mdx, tb[1] + mdy, tb[2] + mdx, tb[3] + mdy]
                        self.tentative_hens[tid]["center"] = (
                            (self.tentative_hens[tid]["box"][0] + self.tentative_hens[tid]["box"][2]) / 2.0,
                            (self.tentative_hens[tid]["box"][1] + self.tentative_hens[tid]["box"][3]) / 2.0,
                        )

                    if abs(cam_dx) > 0.1 or abs(cam_dy) > 0.1:
                        # Keep temporarily occluded hens (lost > 7) moving with camera pan instead of freezing behind
                        for hid, h_info in self.hens.items():
                            if hid not in hen_shifts:
                                hb = h_info["box"]
                                h_info["box"] = [hb[0] + cam_dx, hb[1] + cam_dy, hb[2] + cam_dx, hb[3] + cam_dy]
                                h_info["center"] = (
                                    (h_info["box"][0] + h_info["box"][2]) / 2.0,
                                    (h_info["box"][1] + h_info["box"][3]) / 2.0,
                                )
                        for r_info in self.retired_hens.values():
                            rcx, rcy = r_info["center"]
                            r_info["center"] = (rcx + cam_dx, rcy + cam_dy)

            self.prev_gray = gray
            self.prev_size = (fw, fh)

            # 2. Exact same high-precision comb extractor as uploaded video (imgsz=416 + Hybrid Crimson Rescue)
            fresh = extract_combs(
                display,
                self.model,
                conf_thresh=0.045,
                imgsz=416,
                target_w=fw,
                target_h=fh,
                allow_rescue_fallback=self.poultry_confirmed,
            )
            if any(float(d.get("conf", 0.0)) != 0.55 for d in fresh):
                self.poultry_confirmed = True

            # Instant Frame 0 seeding when tracker starts cleanly (mirrors flask_app.py Frame 0)
            if self.next_hen_number == 1 and not self.hens and fresh:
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
                        max_px = max(int(d.get("comb_px", 0)), int(ex.get("comb_px", 0)))
                        dx = abs(c1[0] - c2[0])
                        dy = abs(c1[1] - c2[1])
                        same_lobe = (max_px >= 2500 and dx <= 85.0 and dy <= 65.0) or (max_px >= 900 and dx <= 48.0 and dy <= 52.0)
                        if check_comb_overlap(b1, b2, c1, c2) or same_lobe:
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
                    disp_id = self.next_display_id
                    self.next_display_id += 1
                    self.hens[hid] = {
                        "box": list(d["box"]),
                        "center": tuple(d["center"]),
                        "lost": 0,
                        "last_seen_fidx": f_idx,
                        "hits": 3,
                        "comb_px": int(d.get("comb_px", 0)),
                        "conf": float(d.get("conf", 0.85)),
                        "display_id": disp_id,
                    }
            else:
                # Stage 1: Match candidates against active hens with adaptive comb-span matching
                matched_dets = set()
                used_hens = set()
                cands = []

                for d_idx, d in enumerate(fresh):
                    dcx, dcy = d["center"]
                    for hid, h in self.hens.items():
                        if h["lost"] > 35:
                            continue
                        hx, hy = h["center"]
                        dist = math.hypot(dcx - hx, dcy - hy)
                        iou = compute_iou(d["box"], h["box"])
                        is_ov = check_comb_overlap(d["box"], h["box"], d["center"], h["center"])
                        max_px = max(int(h.get("comb_px", 0)), int(d.get("comb_px", 0)))
                        dx = abs(dcx - hx)
                        dy = abs(dcy - hy)
                        same_large_comb = (max_px >= 2500 and dx <= 95.0 and dy <= 68.0) or (max_px >= 1200 and dx <= 65.0 and dy <= 55.0)
                        if is_ov or same_large_comb or dist <= 76.0 or (dist <= 92.0 and (iou >= 0.05 or max_px >= 900)):
                            cost = (1.0 - iou) * 0.4 + (dist / 95.0) * 0.6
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
                        0.60 * nb[0] + 0.40 * ob[0],
                        0.60 * nb[1] + 0.40 * ob[1],
                        0.60 * nb[2] + 0.40 * ob[2],
                        0.60 * nb[3] + 0.40 * ob[3],
                    ]
                    self.hens[hid]["center"] = (
                        (self.hens[hid]["box"][0] + self.hens[hid]["box"][2]) / 2.0,
                        (self.hens[hid]["box"][1] + self.hens[hid]["box"][3]) / 2.0,
                    )
                    self.hens[hid]["lost"] = 0
                    self.hens[hid]["last_seen_fidx"] = f_idx
                    self.hens[hid]["hits"] = self.hens[hid].get("hits", 0) + 1
                    self.hens[hid]["conf"] = float(d.get("conf", self.hens[hid].get("conf", 0.85)))
                    if int(d.get("comb_px", 0)) > int(self.hens[hid].get("comb_px", 0)):
                        self.hens[hid]["comb_px"] = int(d.get("comb_px", 0))

                for hid in self.hens:
                    if hid not in used_hens:
                        self.hens[hid]["lost"] += 1

                # Stage 2: Register new hens in spatial order with anti-reboxing + Re-ID
                updated_tentative = set()
                fresh_indices = list(range(len(fresh)))
                if fw < fh:
                    fresh_indices.sort(key=lambda idx: fresh[idx]["center"][1])
                else:
                    fresh_indices.sort(key=lambda idx: fresh[idx]["center"][0])

                for d_idx in fresh_indices:
                    if d_idx in matched_dets:
                        continue
                    d = fresh[d_idx]
                    dcx, dcy = d["center"]
                    if not is_in_zone(dcx, dcy):
                        continue
                    if not (14 <= dcx <= fw - 14 and 4 <= dcy <= fh - 4):
                        continue

                    matched_existing = None
                    best_unmatched_dist = 1e9
                    for hid, h in self.hens.items():
                        if h["lost"] <= 35:
                            max_px = max(int(h.get("comb_px", 0)), int(d.get("comb_px", 0)))
                            dx = abs(dcx - h["center"][0])
                            dy = abs(dcy - h["center"][1])
                            same_lobe = (max_px >= 2500 and dx <= 85.0 and dy <= 65.0) or (max_px >= 900 and dx <= 48.0 and dy <= 52.0)
                            if check_comb_overlap(d["box"], h["box"], d["center"], h["center"]) or same_lobe or math.hypot(dx, dy) < 16.0:
                                matched_existing = hid
                                break
                            if hid not in used_hens:
                                d_lost = math.hypot(dx, dy)
                                reattach_lim = 105.0 if h["lost"] >= 2 else 78.0
                                if d_lost <= reattach_lim and d_lost < best_unmatched_dist:
                                    best_unmatched_dist = d_lost
                                    matched_existing = hid

                    if matched_existing is not None:
                        used_hens.add(matched_existing)
                        self.hens[matched_existing]["box"] = list(d["box"])
                        self.hens[matched_existing]["center"] = tuple(d["center"])
                        self.hens[matched_existing]["lost"] = 0
                        self.hens[matched_existing]["last_seen_fidx"] = f_idx
                        self.hens[matched_existing]["hits"] = self.hens[matched_existing].get("hits", 0) + 1
                        self.hens[matched_existing]["conf"] = float(d.get("conf", self.hens[matched_existing].get("conf", 0.85)))
                        if int(d.get("comb_px", 0)) > int(self.hens[matched_existing].get("comb_px", 0)):
                            self.hens[matched_existing]["comb_px"] = int(d.get("comb_px", 0))
                        continue

                    is_body = any(
                        (abs(dcx - h["center"][0]) <= 12.0 and 6.0 <= (dcy - h["center"][1]) <= 16.0 and d.get("comb_px", 0) < 2)
                        for h in self.hens.values() if h["lost"] <= 20
                    )
                    if is_body:
                        continue

                    det_conf = float(d.get("conf", 0.0))
                    det_px = int(d.get("comb_px", 0))
                    is_strong_comb = (det_conf != 0.55 and det_conf >= 0.36) or (det_conf == 0.55 and det_px >= 600)

                    def _allocate_or_reclaim_id():
                        reclaimed_hid = None
                        best_ret_dist = 115.0
                        for r_hid, r_info in list(self.retired_hens.items()):
                            if r_hid in self.hens:
                                continue
                            r_dist = math.hypot(dcx - r_info["center"][0], dcy - r_info["center"][1])
                            if r_dist < best_ret_dist:
                                best_ret_dist = r_dist
                                reclaimed_hid = r_hid
                        if reclaimed_hid is not None:
                            disp = self.retired_hens[reclaimed_hid].get("display_id")
                            del self.retired_hens[reclaimed_hid]
                            return reclaimed_hid, disp
                        hid_new = self.next_hen_number
                        self.next_hen_number += 1
                        return hid_new, None

                    if is_strong_comb:
                        hid, disp_id = _allocate_or_reclaim_id()
                        self.hens[hid] = {
                            "box": list(d["box"]),
                            "center": tuple(d["center"]),
                            "lost": 0,
                            "last_seen_fidx": f_idx,
                            "hits": 2,
                            "comb_px": det_px,
                            "conf": det_conf,
                            "display_id": disp_id,
                        }
                        continue

                    best_tid = None
                    best_tdist = 75.0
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
                            hid, disp_id = _allocate_or_reclaim_id()
                            self.hens[hid] = {
                                "box": list(d["box"]),
                                "center": tuple(d["center"]),
                                "lost": 0,
                                "last_seen_fidx": f_idx,
                                "hits": t["hits"],
                                "comb_px": det_px,
                                "conf": det_conf,
                                "display_id": disp_id,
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
                        if self.tentative_hens[tid]["lost"] >= 4:
                            del self.tentative_hens[tid]

            # 3. Clean retirement with Re-ID memory
            for r_hid in list(self.retired_hens.keys()):
                if (f_idx - self.retired_hens[r_hid]["retired_at"]) > 210:
                    del self.retired_hens[r_hid]

            for hid in list(self.hens.keys()):
                b = self.hens[hid]["box"]
                cx, cy = self.hens[hid]["center"]
                exited_screen = (
                    cx < 2 or cx > fw - 2 or cy < 2 or cy > fh - 2
                    or b[2] < 2 or b[0] > fw - 2 or b[3] < 2 or b[1] > fh - 2
                )
                lost_too_long = self.hens[hid]["lost"] > 30
                if exited_screen or lost_too_long:
                    if not exited_screen:
                        self.retired_hens[hid] = {
                            "center": (cx, cy),
                            "retired_at": f_idx,
                            "display_id": self.hens[hid].get("display_id"),
                        }
                    del self.hens[hid]

            # 4. Spatial deduplication before rendering
            candidate_hens = [
                hid for hid, h in self.hens.items()
                if (h["lost"] <= 2 or (h.get("hits", 0) >= 2 and h["lost"] <= 5))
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
                    max_px = max(int(self.hens[hid].get("comb_px", 0)), int(self.hens[r_hid].get("comb_px", 0)))
                    dx = abs(c1[0] - c2[0])
                    dy = abs(c1[1] - c2[1])
                    same_lobe = (max_px >= 2500 and dx <= 85.0 and dy <= 65.0) or (max_px >= 900 and dx <= 48.0 and dy <= 52.0)
                    if check_comb_overlap(b1, b2, c1, c2) or same_lobe:
                        overlap = True
                        break
                if not overlap:
                    render_hens.append(hid)

            # Assign continuous sequential display numbers 1, 2, 3...n strictly when rendered
            new_render_hids = [hid for hid in render_hens if self.hens[hid].get("display_id") is None]
            if new_render_hids:
                if fw < fh:
                    new_render_hids.sort(key=lambda hid: self.hens[hid]["center"][1])
                else:
                    new_render_hids.sort(key=lambda hid: self.hens[hid]["center"][0])
                for hid in new_render_hids:
                    self.hens[hid]["display_id"] = self.next_display_id
                    self.next_display_id += 1

            self.max_total_hens = max(self.max_total_hens, self.next_display_id - 1)
            render_hens.sort(key=lambda hid: self.hens[hid].get("display_id") or hid)

            out_detections = []
            for hid in render_hens:
                d = self.hens[hid]
                b = d["box"]
                x1 = int(max(0, min(fw - 1, b[0])))
                y1 = int(max(0, min(fh - 1, b[1])))
                x2 = int(max(0, min(fw - 1, b[2])))
                y2 = int(max(0, min(fh - 1, b[3])))
                if x2 - x1 < 4 or y2 - y1 < 4:
                    continue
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
                "annotated_frame": None,
            }
