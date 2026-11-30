"""Match formal samples without mistaking policy requests for physics ticks."""


def same_sample(observation, *samples):
    step, domain = observation.get("sim_step"), observation.get("step_domain")
    if type(step) is int and domain:
        return all(sample.get("sim_step") == step and sample.get("step_domain") == domain for sample in samples)
    capture = observation.get("capture_id")
    return (isinstance(capture, str) and bool(capture)
            and all(sample.get("capture_id") == capture for sample in samples))
