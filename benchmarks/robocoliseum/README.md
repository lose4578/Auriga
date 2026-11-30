# RoboColiseum comparison protocol

`small-comparison-v1.json` freezes eight scene identities checked against the
recorded Genie revision. Each of Auriga, PyRUA-Lean and Agent2Act runs those eight
cases once, for 24 planned runs. It contains protocol data, not results.

Use the [comparison guide](../../docs/development/robocoliseum-comparison.md)
to bind isolated worktrees, register the three conditions, prepare the existing
queue and collect exact native scores after its completion callback. Each retry
requires a new run directory and a separate execution record.
