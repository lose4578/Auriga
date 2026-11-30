"""robot_wait tool definition for RoboColiseum (the public wording; ``check_wait`` holds the cadence variant).

Under ``robocoliseum.submission_compliance`` the definition is built here alone, so a compliant run never imports
``check_wait`` (``core/submission_host_guard.HARNESS_PRIVATE``). Otherwise ``check_wait.wait_definition`` builds
it (the checker-cadence wording and the ``robocoliseum.wait_until_check`` extension).
"""
from .contract import wait_definition as base_wait_definition

WAIT_HEAD = ('Explicitly hold the measured arm joints and retain gripper commands for 1–256 CoRobot control rows. '
             'Every row consumes the official task budget. ')
WAIT_TAIL = ('Control rows cannot be converted into a fixed physical duration. '
             'Returns saved chronological observations and measured feedback; never infers task success or automatically retries.')
WAIT_DESCRIPTION_COMPLIANT = (WAIT_HEAD + 'robot_observe, wall-clock sleep and a model finishing its response do not '
                              'send rows. Choose a wait when settling is needed. ' + WAIT_TAIL)


def compliant(config):
    return bool(getattr(getattr(config, "robocoliseum", None), "submission_compliance", False))


def wait_definition(config):
    """The robot_wait definition of ``config`` (robocoliseum backend)."""
    if compliant(config):
        # wait_until_check is a forbidden option under compliance (core/submission_compliance.FORBIDDEN_OPTIONS).
        return base_wait_definition(config.robocoliseum.action_timeout_s, WAIT_DESCRIPTION_COMPLIANT)
    from .check_wait import wait_definition as cadence_wait_definition
    return cadence_wait_definition(config)
