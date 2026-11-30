# Explicit native compatibility fixes

`genie-synchronized-inference-pause.patch` applies to GenieSim commit
`1c925cde6ebfef167d34e946d4641f134db89dd0`. Apply it only to a new frozen native
checkout and record the patch in the experiment source binding:

```sh
git apply --check /path/to/genie-synchronized-inference-pause.patch
git apply /path/to/genie-synchronized-inference-pause.patch
```

Archives of unpatched native runs show a small fraction of paused intervals
advancing exactly one 60 Hz tick. Most intervals are stable; this is a
pause-boundary race, not evidence of continuously running physics for the full
inference wait. Such measurements remain failures and are not rewritten or given
a one-tick tolerance.

The pinned Genie `pause_physics()` sets a worker-thread event and calls
`timeline.pause()` without an owner acknowledgement. Isaac Sim 5.1 documents
`timeline.commit()` as applying pending state changes on the main thread.
The patch therefore executes pause and commit through the existing render-loop
scheduler, after the preceding world step has returned, and returns the native
clock/step sampled at that acknowledgement. Subsequent inference runs only after
this receipt. The private diagnostic retains request-to-ack transition time and
strictly checks acknowledgement-to-resume simulation time for zero advancement.
Scheduler timeouts and late results keep their existing semantics.

The official benchmark's previous observation can precede the committed pause.
The patch refreshes the formal observation after acknowledgement and before
policy inference. This uses the existing render capture with `delta_time=0`, adds
no control action and invokes no task evaluator. Paused captures always use that
render owner, including when camera calibration is disabled, so they cannot wait
for a physics tick that the pause intentionally prevents.

These changes apply equally to Auriga, PyRUA-Lean and Agent2Act in the new
comparison. They change pause and capture timing, so old unpatched runs are
historical references. Physical `dt`, scene assets, native task limits, scoring,
and policy algorithms are unchanged. New native evidence must confirm the clock
and observation correspondence; CPU tests alone do not certify it.

`native_diagnostics.py` now reads the active render-camera
`OmniLensDistortionOpenCvPinholeAPI`, including image size and all twelve OpenCV
coefficients, independently of the public observation. Isaac's legacy
`camera_params.cameraOpenCVFx/Fy` are zero in the archived G2 records even though
the active lens has nonzero focal lengths. The check projects with the active
lens and renderer view, then compares against the actual Auriga-published
intrinsics, distortion and pose. It keeps the 2 px threshold, requires aligned
render clocks, and never substitutes public calibration for missing lens readback.
Old archives lack that independent active-lens evidence and remain unverified.
This is a projection/calibration consistency check; it does not establish object
depth accuracy or physical contact geometry.
