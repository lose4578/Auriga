"""robocoliseum.first_segment_only (iteration 2 dex lever, default off): one generic policy paragraph.

Appended to the task text after the public step descriptions (``forward_segments``; nothing without them). It asks
for step 1 only, then stillness, and slow arm motion while a hand holds something. The hosted agent turns it on for
the Newton wok robot with ``--newton-first-stage`` (docs/development/robocoliseum-hosted.md, Dex levers), where the
relay also enforces the slow carry (``replies.limit_carry_speed``) and holds the robot still after the episode ends
its own work.

Compliance (docs/design/robocoliseum-submission-compliance.md, switch texts): no task name, number, threshold, step
count, budget or checker cadence. It refers only to the request's own ``params.segments``. The grasp-confirmation
sentence (raise the held object slightly clear of its support and hold it steadily) is generic grasping practice;
it is also what the native Newton wok scorer's first milestone rewards (``wok_evaluation.WokEvaluator``: lift with
hand contact and no support contact, held), so it is registered as reviewed text, not as neutral.
"""

TEXT = ("Policy for this episode: carry out only step 1 of the step descriptions above, then stop. Confirm a grasp "
        "by raising the held object slightly clear of what it rests on and holding it there steadily. Once step 1 is "
        "done, keep the robot still and end your work; do not start the later steps. While a hand holds an object, "
        "keep that hand closed and move its arm slowly, with no swing or throw.")
