"""
Shared World-Location Spatial Memory, Optical Pan Estimation & Re-ID Engine.

Keeps persistent whole-session world coordinates `(wx, wy)` and neighbor-anchor
relationships for every uniquely numbered hen comb so a hen that hides,
ducks behind cage wires/other hens, gets temporarily blocked, or leaves and
re-enters during back-and-forth panning reclaims its exact original ID without
duplicate counting or sequence gaps.
"""

import math
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np


def estimate_background_pan(
    prev_gray: Optional[np.ndarray],
    curr_gray: Optional[np.ndarray],
    prev_pts: Optional[np.ndarray] = None,
    min_std: float = 12.0,
    max_shift: float = 75.0,
    win_size: int = 21,
    max_level: int = 3,
) -> Tuple[float, float, bool, Optional[np.ndarray]]:
    """
    Estimate global background camera motion `(cam_dx, cam_dy)` between frames.

    Returns `(cam_dx, cam_dy, valid_pan, next_pts)`.
    Rejects blank, heavily occluded, or low-texture frames so cumulative pan
    never drifts randomly while camera is covered.
    """
    if prev_gray is None or curr_gray is None:
        return 0.0, 0.0, False, None

    if prev_gray.shape != curr_gray.shape or prev_gray.size == 0:
        return 0.0, 0.0, False, None

    if float(np.std(prev_gray)) < min_std or float(np.std(curr_gray)) < min_std:
        return 0.0, 0.0, False, None

    pts = prev_pts
    if pts is None or len(pts) < 18:
        pts = cv2.goodFeaturesToTrack(
            prev_gray, maxCorners=110, qualityLevel=0.04, minDistance=22
        )
    if pts is None or len(pts) < 6:
        return 0.0, 0.0, False, None

    nxt, st, err = cv2.calcOpticalFlowPyrLK(
        prev_gray,
        curr_gray,
        pts,
        None,
        winSize=(win_size, win_size),
        maxLevel=max_level,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
    )
    if nxt is None or st is None:
        return 0.0, 0.0, False, None

    st_flat = st.reshape(-1) == 1
    if err is not None:
        st_flat = st_flat & (err.reshape(-1) < 32.0)

    if int(np.count_nonzero(st_flat)) < 6:
        # Refresh corners on prev_gray and retry once cleanly
        fresh_pts = cv2.goodFeaturesToTrack(
            prev_gray, maxCorners=110, qualityLevel=0.04, minDistance=22
        )
        if fresh_pts is None or len(fresh_pts) < 6:
            return 0.0, 0.0, False, None
        nxt, st, err = cv2.calcOpticalFlowPyrLK(
            prev_gray, curr_gray, fresh_pts, None, winSize=(win_size, win_size), maxLevel=max_level
        )
        if nxt is None or st is None:
            return 0.0, 0.0, False, None
        st_flat = st.reshape(-1) == 1
        if err is not None:
            st_flat = st_flat & (err.reshape(-1) < 28.0)
        if int(np.count_nonzero(st_flat)) < 6:
            return 0.0, 0.0, False, None
        pts = fresh_pts

    good_old = pts[st_flat].reshape(-1, 2)
    good_new = nxt[st_flat].reshape(-1, 2)
    deltas = good_new - good_old
    med_dx = float(np.median(deltas[:, 0]))
    med_dy = float(np.median(deltas[:, 1]))
    mad_x = float(np.median(np.abs(deltas[:, 0] - med_dx)))
    mad_y = float(np.median(np.abs(deltas[:, 1] - med_dy)))

    # Keep trackable next points within frame bounds; reseed when sparse
    h, w = curr_gray.shape[:2]
    in_bounds = (
        (good_new[:, 0] >= 8)
        & (good_new[:, 0] < w - 8)
        & (good_new[:, 1] >= 8)
        & (good_new[:, 1] < h - 8)
    )
    kept_new = good_new[in_bounds].reshape(-1, 1, 2)
    if len(kept_new) < 24:
        kept_new = cv2.goodFeaturesToTrack(
            curr_gray, maxCorners=110, qualityLevel=0.04, minDistance=22
        )

    # Reject chaotic / blurry occlusion frames (e.g. hand covering lens)
    max_mad = max(5.0, min(14.0, max_shift * 0.12))
    if mad_x > max_mad or mad_y > max_mad:
        return 0.0, 0.0, False, kept_new

    # Deadband tiny sub-pixel sensor noise (< 0.25 px)
    if abs(med_dx) < 0.25:
        med_dx = 0.0
    if abs(med_dy) < 0.25:
        med_dy = 0.0

    # Clamp single-step pan spikes to prevent optical-flow corruption
    if abs(med_dx) > max_shift or abs(med_dy) > max_shift * 0.8:
        return 0.0, 0.0, False, kept_new

    return med_dx, med_dy, True, kept_new


def comb_red_evidence(
    frame_bgr: Optional[np.ndarray],
    box: List[float],
    expand_px: int = 8,
) -> Tuple[int, float]:
    """
    Count red/pink comb pixels inside (and slightly around) `box`.

    Returns `(red_px, fill_ratio)` to stop LK-only drifted boxes from lingering
    on white chest feathers, feed troughs, or gray cage wire.
    """
    if frame_bgr is None or frame_bgr.size == 0 or len(box) < 4:
        return 0, 0.0

    fh, fw = frame_bgr.shape[:2]
    x1 = max(0, int(math.floor(box[0])) - expand_px)
    y1 = max(0, int(math.floor(box[1])) - expand_px)
    x2 = min(fw, int(math.ceil(box[2])) + expand_px)
    y2 = min(fh, int(math.ceil(box[3])) + expand_px)
    if x2 <= x1 + 2 or y2 <= y1 + 2:
        return 0, 0.0

    crop = frame_bgr[y1:y2, x1:x2]
    b = crop[:, :, 0].astype(np.int16)
    g = crop[:, :, 1].astype(np.int16)
    r = crop[:, :, 2].astype(np.int16)
    red_mask = (r > 70) & ((r - g) >= 16) & ((r - b) >= 18) & (r * 100 >= g * 114)
    red_px = int(np.count_nonzero(red_mask))
    area = max(1, crop.shape[0] * crop.shape[1])
    return red_px, float(red_px) / float(area)


def snapshot_neighbor_anchors(
    hid: int,
    cx: float,
    cy: float,
    active_hens: Dict[int, dict],
    max_anchors: int = 5,
) -> List[Tuple[int, float, float]]:
    """Capture relative `(other_hid, dx_from_other, dy_from_other)` to confirmed visible neighbors."""
    candidates: List[Tuple[float, int, float, float]] = []
    for o_hid, o_info in active_hens.items():
        if o_hid == hid:
            continue
        if o_info.get("display_id") is None:
            continue
        if int(o_info.get("lost", 0)) > 4:
            continue
        ocx, ocy = o_info["center"]
        d = math.hypot(cx - ocx, cy - ocy)
        if 12.0 <= d <= 420.0:
            candidates.append((d, int(o_hid), float(cx - ocx), float(cy - ocy)))
    candidates.sort(key=lambda t: t[0])
    return [(o_hid, dx, dy) for _, o_hid, dx, dy in candidates[:max_anchors]]


class WorldLocationRegistry:
    """
    Persistent session-wide spatial memory mapping each numbered hen ID to its
    AI-grounded world coordinate `(wx, wy)` and visible neighbor anchors.
    """

    def __init__(self, max_entries: int = 500):
        self.max_entries = max_entries
        self.archived: Dict[int, dict] = {}

    def clear(self) -> None:
        self.archived.clear()

    def _evict_if_full(self) -> None:
        while len(self.archived) > self.max_entries:
            oldest_hid = min(
                self.archived.keys(),
                key=lambda k: self.archived[k].get("retired_at", 0),
            )
            self.archived.pop(oldest_hid, None)

    def pop_by_display_id(self, display_id: Optional[int]) -> None:
        if display_id is None:
            return
        to_del = [k for k, v in self.archived.items() if v.get("display_id") == display_id]
        for k in to_del:
            self.archived.pop(k, None)

    def archive(
        self,
        hid: int,
        info: dict,
        cum_pan_x: float,
        cum_pan_y: float,
        frame_idx: int,
        active_hens: Dict[int, dict],
        reason: str = "lost",
    ) -> None:
        """Store an AI-grounded persistent location record when a numbered hen leaves view or hides."""
        disp_id = info.get("display_id")
        if disp_id is None:
            return

        # Always prefer last clean AI-confirmed world coordinate over drifted LK position
        wx = float(info.get("ai_wx", info["center"][0] - cum_pan_x))
        wy = float(info.get("ai_wy", info["center"][1] - cum_pan_y))
        last_cx = float(info.get("ai_last_cx", info["center"][0]))
        last_cy = float(info.get("ai_last_cy", info["center"][1]))
        last_pan_x = float(info.get("ai_last_pan_x", cum_pan_x))
        last_pan_y = float(info.get("ai_last_pan_y", cum_pan_y))

        anchors = snapshot_neighbor_anchors(hid, last_cx, last_cy, active_hens)
        if not anchors and info.get("anchors"):
            anchors = list(info["anchors"])

        self.pop_by_display_id(disp_id)
        self.archived[int(hid)] = {
            "hid": int(hid),
            "display_id": int(disp_id),
            "wx": wx,
            "wy": wy,
            "last_cx": last_cx,
            "last_cy": last_cy,
            "last_pan_x": last_pan_x,
            "last_pan_y": last_pan_y,
            "retire_pan_x": float(cum_pan_x),
            "retire_pan_y": float(cum_pan_y),
            "box": [float(v) for v in info["box"]],
            "comb_px": int(info.get("comb_px", 0)),
            "hits": int(info.get("hits", 1)),
            "retired_at": int(frame_idx),
            "reason": str(reason),
            "anchors": anchors,
        }
        self._evict_if_full()

    def predict_screen_pos(
        self,
        rec: dict,
        active_hens: Dict[int, dict],
        cum_pan_x: float,
        cum_pan_y: float,
    ) -> Tuple[float, float, float, int]:
        """
        Predict where `rec` would appear in the current frame.

        Returns `(pred_cx, pred_cy, max_match_radius, num_valid_anchors)`.
        Uses neighbor anchors first when active neighbors agree (cancels long-term
        optical-flow drift), falling back to global world coords `wx + cum_pan`.
        """
        world_cx = rec["wx"] + cum_pan_x
        world_cy = rec["wy"] + cum_pan_y

        anchor_preds: List[Tuple[float, float]] = []
        for b_hid, rel_dx, rel_dy in rec.get("anchors", []):
            b_info = active_hens.get(b_hid)
            if b_info is None or b_info.get("display_id") is None:
                continue
            if int(b_info.get("lost", 0)) > 6:
                continue
            # Use neighbor's current AI-grounded / smooth position
            bcx, bcy = b_info["center"]
            px = bcx + rel_dx
            py = bcy + rel_dy
            # Reject wildly corrupted single anchor compared to global world map
            if math.hypot(px - world_cx, py - world_cy) <= 185.0:
                anchor_preds.append((px, py))

        if len(anchor_preds) >= 2:
            med_x = float(np.median([p[0] for p in anchor_preds]))
            med_y = float(np.median([p[1] for p in anchor_preds]))
            inliers = [
                p for p in anchor_preds if math.hypot(p[0] - med_x, p[1] - med_y) <= 32.0
            ]
            if len(inliers) >= 2:
                cx = float(np.mean([p[0] for p in inliers]))
                cy = float(np.mean([p[1] for p in inliers]))
                return cx, cy, 82.0, len(inliers)

        if len(anchor_preds) == 1:
            ax, ay = anchor_preds[0]
            if math.hypot(ax - world_cx, ay - world_cy) <= 135.0:
                return 0.65 * ax + 0.35 * world_cx, 0.65 * ay + 0.35 * world_cy, 72.0, 1

        # Zero visible anchors (full occlusion / complete pan-away and pan-back):
        pan_delta = math.hypot(
            cum_pan_x - rec.get("last_pan_x", cum_pan_x),
            cum_pan_y - rec.get("last_pan_y", cum_pan_y),
        )
        # If stationary camera (low pan delta), tight/medium stall window; if returned from pan, allow slight drift
        radius = 68.0 if pan_delta <= 40.0 else (76.0 if pan_delta <= 260.0 else 70.0)
        return world_cx, world_cy, radius, 0

    def match_detections(
        self,
        unmatched_det_indices: List[int],
        ai_dets: List[dict],
        active_hens: Dict[int, dict],
        cum_pan_x: float,
        cum_pan_y: float,
        frame_w: int,
        frame_h: int,
    ) -> List[Tuple[int, dict]]:
        """
        Perform global optimal 1-to-1 Re-ID matching between `unmatched_det_indices`
        and archived numbered hens in `self.archived`.

        Returns list of `(det_idx, archived_record)` pairs that reclaimed an ID.
        Automatically pops matched records from `self.archived`.
        """
        if not unmatched_det_indices or not self.archived:
            return []

        active_display_ids = {
            info.get("display_id")
            for info in active_hens.values()
            if info.get("display_id") is not None
        }

        pairs: List[Tuple[float, int, int]] = []  # (norm_cost, det_idx, r_hid)
        for r_hid, rec in list(self.archived.items()):
            if r_hid in active_hens:
                continue
            disp_id = rec.get("display_id")
            if disp_id is None or disp_id in active_display_ids:
                continue

            pred_cx, pred_cy, max_r, n_anch = self.predict_screen_pos(
                rec, active_hens, cum_pan_x, cum_pan_y
            )
            world_cx = rec["wx"] + cum_pan_x
            world_cy = rec["wy"] + cum_pan_y
            # Only consider predictions near or inside the visible viewport
            in_view_pred = not (
                pred_cx < -70.0
                or pred_cx > frame_w + 70.0
                or pred_cy < -55.0
                or pred_cy > frame_h + 55.0
            )
            in_view_world = not (
                world_cx < -70.0
                or world_cx > frame_w + 70.0
                or world_cy < -55.0
                or world_cy > frame_h + 55.0
            )
            if not in_view_pred and not in_view_world:
                continue

            r_px = max(1, int(rec.get("comb_px", 0)))
            for d_idx in unmatched_det_indices:
                det = ai_dets[d_idx]
                dcx, dcy = det["center"]
                dist = math.hypot(dcx - pred_cx, dcy - pred_cy)
                wdist = math.hypot(dcx - world_cx, dcy - world_cy)

                use_world_fallback = (
                    n_anch > 0
                    and in_view_world
                    and wdist <= 58.0
                    and abs(dcy - world_cy) <= 48.0
                )
                use_pred = in_view_pred and dist <= max_r and abs(dcy - pred_cy) <= (54.0 if n_anch == 0 else 62.0)

                if not use_pred and not use_world_fallback:
                    continue

                eff_dist = dist if use_pred else wdist * 1.05
                eff_max_r = max_r if use_pred else 58.0
                d_px = max(1, int(det.get("comb_px", 0)))
                size_ratio = float(max(d_px, r_px)) / float(max(1, min(d_px, r_px)))
                if eff_dist > 38.0 and size_ratio > 7.5:
                    continue

                # Favor anchor-backed matches and closer spatial proximity
                anch_factor = 0.78 if (use_pred and n_anch >= 2) else (0.90 if (use_pred and n_anch == 1) else 1.0)
                norm_cost = (eff_dist / max(1.0, eff_max_r)) * anch_factor
                pairs.append((norm_cost, d_idx, r_hid))

        if not pairs:
            return []

        pairs.sort(key=lambda t: t[0])
        matched_dets = set()
        matched_hids = set()
        results: List[Tuple[int, dict]] = []

        for _, d_idx, r_hid in pairs:
            if d_idx in matched_dets or r_hid in matched_hids:
                continue
            matched_dets.add(d_idx)
            matched_hids.add(r_hid)
            rec = self.archived.pop(r_hid)
            results.append((d_idx, rec))

        return results
