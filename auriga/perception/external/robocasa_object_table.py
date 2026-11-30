"""RoboCasa object table: SAM 3.1 text masks of one actor image lifted to 3-D on the RoboCasa worker's world maps.

One call reads the stored RGB of one camera of one observation (the image the actor was given), sends it with the
model's own noun phrases to the SAM 3.1 text-segmentation service (``robocasa.sam_endpoint``, ``POST /segment``,
outside the robot lock), keeps the highest-scoring masks up to ``robocasa.object_table_max_rows`` and asks the worker
(``Harness.backend_query('lift_masks')``, serialized with execution) to lift each mask to 3-D on the world map
recorded at that observation's sim_step. The harness never adds, chooses or derives labels. Service failures,
timeouts and a pruned world map return status 'unavailable' with a short reason; nothing raises into a reply.

Load: one ``/segment`` request in flight per run (``ObjectTableState``; a second call waits for the slot within the
same timeout), and every request carries ``max_queue_s`` so a service that sheds expired requests does not spend GPU
time on abandoned ones. Results are memoised per observation, camera and parameters for the run.

Ported unchanged from the v1 adaptation (``auriga/robocasa_perception.py``): the result is model-visible, so its
fields, order and text stay the v1 bytes under the parity configuration. ``runtime`` is the run's Harness (its
``latest`` observation, ``store``, ``backend_query`` and ``image_settings``).
"""
from __future__ import annotations

import base64
from collections import OrderedDict
from dataclasses import dataclass, field
import http.client
import json
import threading
import time
import urllib.error
import urllib.request

import numpy as np

from ...robot.backends.robocasa.object_lift import (PIXEL_ORDER, RING_PX_DEFAULT, RING_PX_RANGE,
                                                     SELF_EXCLUSION_RANGE_M, encode_mask)

SOURCE = "SAM 3.1 text masks on the actor RGB; 3D = world-map points of the mask pixels (visible surface only)"
# The v1 camera ids in their v1 enum order; a run publishes a subset (navview only with legacy_navview_camera).
CAMERAS = ("agentview", "wrist", "navview")
MAX_LABELS, MAX_LABEL_CHARS = 16, 80
SCORE_THRESHOLD_RANGE, SCORE_THRESHOLD_DEFAULT = (0.1, 0.9), 0.5   # the service's own default threshold
MAX_PER_LABEL_RANGE, MAX_PER_LABEL_DEFAULT = (1, 10), 5
SELF_EXCLUSION_DEFAULT_M = 0.03   # clearance.SELF_EXCLUSION_M (same robot-pixel rule as the clearance evidence)
MEMO_SIZE = 8
COLUMNS = ["id", "label", "mask_score", "centre_m", "top_z", "bottom_z", "length", "width", "yaw_deg", "ring_z_m",
           "centroid_px", "pixel_bbox", "n_points"]
EVENT = "robocasa.object_table"


@dataclass(frozen=True)
class ObjectTableSettings:
    """The run's service settings (robocasa.sam_endpoint, sam_timeout_s, object_table_max_rows) and its cameras."""
    endpoint: str
    timeout_s: float
    max_rows: int
    cameras: tuple = CAMERAS


@dataclass
class ObjectTableState:
    """Per-run memo of recent results and the single in-flight /segment slot (actor and program calls share it)."""
    memo: OrderedDict = field(default_factory=OrderedDict)
    slot: threading.BoundedSemaphore = field(default_factory=lambda: threading.BoundedSemaphore(1))
    lock: threading.Lock = field(default_factory=threading.Lock)

    def get(self, key):
        with self.lock:
            if key not in self.memo:
                return None
            self.memo.move_to_end(key)
            return self.memo[key]

    def put(self, key, value):
        with self.lock:
            self.memo[key] = value
            while len(self.memo) > MEMO_SIZE:
                self.memo.popitem(last=False)


class ServiceError(RuntimeError):
    pass


def segment(endpoint, body, timeout_s):
    """POST {endpoint}/segment; the parsed reply or ServiceError(<short reason>). body.max_queue_s = timeout_s: the
    longest the service may hold the request queued behind its GPU lock before shedding it (the client is gone)."""
    body = dict(body, max_queue_s=round(float(timeout_s), 3))
    request = urllib.request.Request(endpoint.rstrip("/") + "/segment", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            answer = json.loads(response.read())
    except urllib.error.HTTPError as error:
        try:
            answer = json.loads(error.read())
        except Exception:
            raise ServiceError("http_" + str(error.code)) from None
    except (urllib.error.URLError, http.client.HTTPException, OSError, ValueError) as error:
        raise ServiceError(type(error).__name__ + ":" + str(getattr(error, "reason", error))[:120]) from None
    if not isinstance(answer, dict) or answer.get("status") != "ok":
        raise ServiceError(str((answer or {}).get("error", "service_error"))[:120] if isinstance(answer, dict)
                           else "service_error")
    return answer


def _number(arguments, name, default, bounds, integer=False):
    value = arguments.get(name, default)
    kinds = (int,) if integer else (int, float)
    if type(value) not in kinds or not bounds[0] <= value <= bounds[1]:
        raise ValueError(f"invalid_{name}")
    return value if integer else float(value)


def parameters(arguments, cameras=CAMERAS):
    """Validated effective parameters (defaults filled); ValueError('invalid_<field>') otherwise."""
    labels = arguments.get("labels")
    if not isinstance(labels, list) or not 1 <= len(labels) <= MAX_LABELS:
        raise ValueError("invalid_labels")
    cleaned = []
    for label in labels:
        if not isinstance(label, str) or not label.strip() or len(label.strip()) > MAX_LABEL_CHARS:
            raise ValueError("invalid_labels")
        if label.strip() not in cleaned:
            cleaned.append(label.strip())
    camera = arguments.get("camera", "agentview")
    if camera not in cameras:
        raise ValueError("invalid_camera")
    observation_id = arguments.get("observation_id")
    if observation_id is not None and (not isinstance(observation_id, str) or not observation_id):
        raise ValueError("invalid_observation_id")
    overlay = arguments.get("overlay", True)
    if type(overlay) is not bool:
        raise ValueError("invalid_overlay")
    return dict(labels=cleaned, camera=camera, observation_id=observation_id,
                score_threshold=_number(arguments, "score_threshold", SCORE_THRESHOLD_DEFAULT, SCORE_THRESHOLD_RANGE),
                max_per_label=_number(arguments, "max_per_label", MAX_PER_LABEL_DEFAULT, MAX_PER_LABEL_RANGE, True),
                ring_px=_number(arguments, "ring_px", RING_PX_DEFAULT, RING_PX_RANGE, True),
                self_exclusion_m=_number(arguments, "self_exclusion_m", SELF_EXCLUSION_DEFAULT_M, SELF_EXCLUSION_RANGE_M),
                overlay=overlay)


def _decode(entry, height, width):
    bits = np.unpackbits(np.frombuffer(base64.b64decode(entry["mask_b64"]), np.uint8))
    if bits.size < height * width:
        raise ServiceError("short_mask")
    return bits[:height * width].reshape(height, width).astype(bool)


def _overlay(image_bytes, rows, masks, settings):
    """JPEG of the source image with each row's mask contour and its id at centroid_px."""
    import cv2
    from PIL import Image
    from ...core.storage.images import encode_image
    from .object_table import _draw_label
    image = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
    for mask in masks:
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(image, contours, -1, (0, 255, 0), 1, cv2.LINE_AA)
    for row in rows:
        r, c = row[COLUMNS.index("centroid_px")]
        cv2.circle(image, (int(c), int(r)), 2, (0, 255, 255), -1)
        _draw_label(image, row[0], c, r - 9, scale=0.35)
    data, _ = encode_image(Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)), settings, storage=True)
    return data


def _latest_flag(runtime, observation_id):
    """True while observation_id is still the Harness's latest observation at reply time: only then do centroid_px
    values refer to the image that robot_action target_px resolves on."""
    latest = getattr(runtime, "latest", None)
    return bool(latest) and latest.get("observation_id") == observation_id


def _unavailable(params, reason, **context):
    return dict(status="unavailable", reason=reason, source=SOURCE, **context, effective_params=params)


def object_table(runtime, state, settings, arguments, correlation):
    """(model-visible result, overlay JPEG bytes or None, original rgb_ref or None)."""
    started = time.monotonic()
    params = parameters(arguments, settings.cameras)
    max_rows = int(settings.max_rows)
    if params["observation_id"] is None:
        latest = getattr(runtime, "latest", None)
        if latest is None:
            return _unavailable(dict(params, max_rows=max_rows), "no_observation"), None, None
        params["observation_id"] = latest["observation_id"]
    shown = dict(params, max_rows=max_rows)
    try:
        bundle = runtime.store.read("observation", params["observation_id"])
    except Exception:
        return _unavailable(shown, "unknown_observation"), None, None
    camera = next((item for item in bundle.get("cameras") or () if item.get("camera_id") == params["camera"]), None)
    context = dict(camera=params["camera"], observation_id=params["observation_id"], sim_step=bundle.get("sim_step"))
    if camera is None or type(bundle.get("sim_step")) is not int:
        return _unavailable(shown, "camera_or_sim_step_missing_in_observation", **context), None, None
    key = (params["observation_id"], params["camera"], tuple(params["labels"]), params["score_threshold"],
           params["max_per_label"], params["ring_px"], params["self_exclusion_m"], max_rows)
    cached = state.get(key)
    if cached is not None:
        result, overlay, original = cached
        result = dict(result, cache_hit=True, latest_observation=_latest_flag(runtime, params["observation_id"]),
                      effective_params=dict(result["effective_params"], overlay=params["overlay"]))
        runtime.store.event(EVENT, dict(observation_id=params["observation_id"], camera=params["camera"], cache_hit=True,
                                        latency_s=round(time.monotonic() - started, 3)),
                            correlation, world_kind="internal")
        return result, overlay if params["overlay"] else None, original
    _info, image_bytes = runtime.store.resolve_artifact(camera["rgb_ref"])
    timeout = float(settings.timeout_s)
    deadline = time.monotonic() + timeout
    try:
        if not state.slot.acquire(timeout=timeout):   # another object_table call of this run held it for the budget
            raise ServiceError("client_slot_busy")
        try:
            remaining = deadline - time.monotonic()
            if remaining < 0.5:
                raise ServiceError("client_slot_busy")
            answer = segment(settings.endpoint,
                             dict(image_b64=base64.b64encode(image_bytes).decode("ascii"), phrases=params["labels"],
                                  threshold=params["score_threshold"], max_per_phrase=params["max_per_label"]),
                             remaining)
        finally:
            state.slot.release()
        width, height = (int(v) for v in answer["image_size"])
        sam_s = time.monotonic() - started
        instances = []   # (score, label, mask), all phrases
        found = {label: 0 for label in params["labels"]}
        for entry in answer.get("phrases") or ():
            label = entry.get("phrase")
            if label not in found:
                continue
            for item in entry.get("instances") or ():
                mask = _decode(item, height, width)
                if mask.any():
                    instances.append((float(item["score"]), label, mask))
                    found[label] += 1
    except (ServiceError, KeyError, TypeError, ValueError) as error:
        reason = str(error) if isinstance(error, ServiceError) else "invalid_service_reply:" + type(error).__name__
        runtime.store.event(EVENT, dict(observation_id=params["observation_id"], camera=params["camera"],
                                        status="unavailable", reason=reason,
                                        latency_s=round(time.monotonic() - started, 3)),
                            correlation, world_kind="internal")
        return _unavailable(shown, "sam_service_unavailable:" + reason, **context), None, None
    instances.sort(key=lambda item: -item[0])
    kept, over_cap = instances[:max_rows], instances[max_rows:]
    lift_started = time.monotonic()
    try:
        lifted = runtime.backend_query("lift_masks", dict(
            camera=params["camera"], sim_step=bundle["sim_step"], ring_px=params["ring_px"],
            self_exclusion_m=params["self_exclusion_m"], masks=[encode_mask(mask) for _s, _l, mask in kept]),
            correlation) if kept else None
    except Exception as error:   # worker error or query unavailable: reported, never raised into the reply
        lifted = dict(status="error", reason="lift_failed:" + str(error)[:120])
    lift_s = time.monotonic() - lift_started
    if lifted is not None and lifted.get("status") != "ok":
        reason = lifted.get("reason") or "lift_failed"
        runtime.store.event(EVENT, dict(observation_id=params["observation_id"], camera=params["camera"],
                                        status="unavailable", reason=reason, service_version=answer.get("version")),
                            correlation, world_kind="internal")
        return _unavailable(shown, reason, **context), None, None
    rows, row_masks, dropped, exclusions = [], [], [], {}
    per_label = {label: dict(ids=[], dropped_no_points=0, omitted=0) for label in params["labels"]}
    for (score, label, mask), measured in zip(kept, (lifted or {}).get("masks") or ()):
        if measured.get("status") != "measured":
            per_label[label]["dropped_no_points"] += 1
            dropped.append(dict(label=label, mask_score=round(score, 3), n_mask_px=measured.get("n_mask_px"),
                                invalid_px=measured.get("invalid_px"), far_px=measured.get("far_px"),
                                robot_excluded_px=measured.get("robot_excluded_px")))
            continue
        oid = "o%d" % (len(rows) + 1)
        per_label[label]["ids"].append(oid)
        rows.append([oid, label, round(score, 3), measured["centre_m"], measured["top_z"], measured["bottom_z"],
                     measured["length"], measured["width"], measured["yaw_deg"], measured["ring_z_m"],
                     measured["centroid_px"], measured["pixel_bbox"], measured["n_points"]])
        row_masks.append(mask)
        excluded = {name: measured[name] for name in ("robot_excluded_px", "far_px", "invalid_px") if measured.get(name)}
        if excluded:
            exclusions[oid] = excluded
    for _score, label, _mask in over_cap:
        per_label[label]["omitted"] += 1
    labels = []
    for label in params["labels"]:
        item = per_label[label]
        status = ("found" if item["ids"] else "none_above_threshold" if not found[label]
                  else "dropped_no_points" if item["dropped_no_points"] else "omitted_over_row_cap")
        labels.append(dict(label=label, status=status, ids=item["ids"],
                           **{name: item[name] for name in ("dropped_no_points", "omitted") if item[name]}))
    if lifted is not None:
        shown["far_range_m"] = lifted.get("far_range_m")
    result = dict(status="ok", source=SOURCE, **context,
                  map_sim_step=(lifted or {}).get("map_sim_step"), map_age_steps=(lifted or {}).get("map_age_steps"),
                  pixel_order=PIXEL_ORDER, columns=COLUMNS, rows=rows, labels=labels, omitted=len(over_cap),
                  service_version=answer.get("version"), cache_hit=False,
                  latest_observation=_latest_flag(runtime, params["observation_id"]), effective_params=shown)
    if exclusions:
        result["excluded_px"] = exclusions
    overlay = None
    try:
        overlay = _overlay(image_bytes, rows, row_masks, runtime.image_settings)
    except Exception as error:   # the table stays valid without its picture
        result["overlay_error"] = type(error).__name__
    runtime.store.event(EVENT, dict(
        observation_id=params["observation_id"], camera=params["camera"], status="ok", cache_hit=False,
        service_version=answer.get("version"), image_sha256=answer.get("image_sha256"),
        service_cache_hit=answer.get("cache_hit"), service_timing=answer.get("timing"),
        latency_s=round(time.monotonic() - started, 3), sam_s=round(sam_s, 3), lift_s=round(lift_s, 3),
        instances=len(instances), rows=len(rows), omitted=len(over_cap), dropped=dropped,
        robot_boxes=(lifted or {}).get("robot_boxes")), correlation, world_kind="internal")
    state.put(key, (result, overlay, camera["rgb_ref"]))
    return result, overlay if params["overlay"] else None, camera["rgb_ref"]


def handle(runtime, state, settings, arguments, correlation):
    """ToolResponse of object_table: the table as data plus at most one overlay image."""
    from ...core.storage.images import image_settings, image_url
    from ...core.tool_output import ToolOutput, ToolResponse
    result, overlay, original = object_table(runtime, state, settings, arguments, correlation)
    content = ToolOutput(result).content_parts()
    if overlay is not None:
        image_config = runtime.image_settings if runtime.image_settings is not None else image_settings(None)
        reference = runtime.store.put_artifact(overlay, "geometry_overlay", "image/jpeg")
        url, encoding = image_url(overlay, image_config)
        content.append(dict(type="inputImage", imageUrl=url))
        runtime.store.event("geometry.overlay_delivered", {
            "image_ref": reference, "source_sha256": encoding["sha256"], "sha256": encoding["sha256"],
            "encoding": encoding, "original_rgb_ref": original, "camera_id": result.get("camera"),
            "source_kind": "robocasa_object_table_overlay",
            "delivered_to_model": not bool((correlation or {}).get("program_id"))},
            correlation, world_kind="internal")
    return ToolResponse(content, data=result)
