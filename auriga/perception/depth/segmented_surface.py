"""Lift model-selected SAM masks using only a saved formal RGB-D observation.

The SAM HTTP contract is shared with Auriga-Robocasa. No native scene or evaluator
query is involved. Results describe visible surfaces, not complete object poses.
"""
import base64
import json
import urllib.request

import numpy as np

from ...core.contracts import digest
from ...core.tool_output import ToolOutput
from ...runtime.tools.registry import ToolSpec
from .depth_capture import validate_depth_archive


def lift_mask(mask, depth, valid, k, transform, distortion=None):
    """Return visible surface bounds in the calibrated reference frame, metres."""
    if mask.shape != depth.shape or mask.shape != valid.shape:
        raise ValueError('segmentation_depth_shape_mismatch')
    rows, cols = np.nonzero(mask & valid & np.isfinite(depth) & (depth > 0))
    if not len(rows):
        return dict(available=False, reason='mask_has_no_valid_depth', point_count=0)
    z = depth[rows, cols]
    from .depth_geometry import _unproject
    coefficients = np.asarray([] if distortion is None else distortion, dtype=float)
    if coefficients.ndim != 1 or coefficients.size not in (0, 4, 5, 8, 12, 14) or not np.isfinite(coefficients).all():
        raise ValueError('unsupported_or_nonfinite_opencv_distortion')
    camera = dict(K=np.asarray(k, dtype=float), D=coefficients, T=np.asarray(transform, dtype=float))
    # Mask pixels remain in the original distorted RGB raster. Invert the
    # same observation's lens model before multiplying by optical-axis depth.
    points = _unproject(camera, np.stack((cols, rows), axis=1), z)
    centre = np.median(points, axis=0)
    low, high = points.min(axis=0), points.max(axis=0)
    return dict(available=True, centre_m=centre.tolist(), min_m=low.tolist(), max_m=high.tolist(),
                extent_m=(high-low).tolist(), point_count=len(points),
                centroid_pixel_xy=[float(np.median(cols)), float(np.median(rows))])


def make_tool(runtime):
    schema = dict(type='object', additionalProperties=False, required=['observation_id', 'camera_id', 'labels'], properties={
        'observation_id': dict(type='string', description='Saved formal RGB-D observation reference. No new frame or physical action is acquired.'),
        'camera_id': dict(type='string', description='Camera ID from that observation, normally head, hand_left, or hand_right.'),
        'labels': dict(type='array', minItems=1, maxItems=16, items=dict(type='string', minLength=1, maxLength=80),
                       description='Your visual noun phrases for SAM segmentation. The tool does not choose or invent object names.'),
        'score_threshold': dict(type='number', minimum=0, maximum=1, default=.5,
                                description='SAM match-confidence threshold, dimensionless [0,1], default 0.5. Confidence is not geometric accuracy.'),
        'max_per_label': dict(type='integer', minimum=1, maximum=10, default=5,
                              description='Maximum masks per phrase, default 5; multiple matches remain separate candidates.'),
    })
    def invoke(context, args, correlation):
        base = dict(observation_id=args['observation_id'], camera_id=args['camera_id'],
                    physical_steps_executed=0, geometry_scope='visible mask surface only; no hidden object pose or task success')
        try:
            camera = runtime.geometry.camera(runtime.identity, args['observation_id'], args['camera_id'])
            frame = camera['frame']
            if frame.get('depth_available') is False:
                return ToolOutput(dict(base, status='unavailable', reason=frame['depth_unavailable_reason'])).response()
            _, depth_bytes = runtime.store.resolve_artifact(frame['depth_ref'])
            depth, valid = validate_depth_archive(depth_bytes, frame)
            _, rgb = runtime.store.resolve_artifact(frame['rgb_ref'])
            cfg = runtime.config.robocoliseum
            if not cfg.sam_endpoint:
                return ToolOutput(dict(base, status='unavailable', reason='sam_service_not_configured')).response()
            key = digest([frame['rgb_ref'], frame['depth_ref'], args])
            cached = runtime.store.read_state('segmented_surface', key)
            if cached is not None:
                return ToolOutput(cached).response()
            body = dict(image_b64=base64.b64encode(rgb).decode('ascii'), phrases=args['labels'],
                        threshold=args.get('score_threshold', .5), max_per_phrase=args.get('max_per_label', 5),
                        max_queue_s=cfg.sam_timeout_s)
            request = urllib.request.Request(cfg.sam_endpoint.rstrip('/')+'/segment',
                data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'}, method='POST')
            with urllib.request.urlopen(request, timeout=cfg.sam_timeout_s) as response:
                answer = json.loads(response.read())
            if answer.get('status') != 'ok' or answer.get('image_size') != [frame['width'], frame['height']]:
                raise ValueError('segmentation_image_or_status_mismatch')
            distortion = camera.get('D')
            surfaces = []
            for phrase in answer.get('phrases', []):
                if phrase.get('phrase') not in args['labels']:
                    raise ValueError('segmentation_label_mismatch')
                for instance in phrase.get('instances', [])[:args.get('max_per_label', 5)]:
                    bits = np.unpackbits(np.frombuffer(base64.b64decode(instance['mask_b64'], validate=True), dtype=np.uint8))
                    count = frame['height'] * frame['width']
                    if bits.size < count:
                        raise ValueError('segmentation_mask_truncated')
                    mask = bits[:count].reshape(frame['height'], frame['width']).astype(bool)
                    value = lift_mask(mask, depth, valid, camera['K'], camera['T'], distortion)
                    surfaces.append(dict(label=phrase['phrase'], mask_confidence=instance['score'], **value))
            result = dict(base, status='available', frame_id=camera['reference_frame_id'], surfaces=surfaces)
            runtime.store.set_state('segmented_surface', key, result)
            return ToolOutput(result).response()
        except (ValueError, KeyError, OSError, TypeError) as error:
            return ToolOutput(dict(base, status='unavailable', reason=str(error)[:200])).response()
    return ToolSpec(dict(type='function', name='object_table', inputSchema=schema,
        description='Segment your labels in saved RGB and measure each visible surface using that same formal depth and calibration. Read-only; missing calibration remains unavailable.'),
        invoke, frozenset({'actor', 'program'}), 'read', api_version='1.0',
        output_schemas={'data': dict(type='object', required=['status', 'physical_steps_executed'])})
