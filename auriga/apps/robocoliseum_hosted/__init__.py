"""RoboColiseum hosted mode: serve robocoliseum.ai job sessions through the official tunnel client.

One agent process (:mod:`.agent`) = one tunnel = one session at a time; parallelism is the
number of agent processes (``scripts/robocoliseum_hosted.sh``). Each session runs a fresh
Auriga episode (:mod:`.episode`) selected by the first request's robot (:mod:`.routing`,
:mod:`.embodiments`), behind a per-answer time budget and a no-error reply guarantee
(:mod:`.session`, :mod:`.replies`). See docs/development/robocoliseum-hosted.md.
"""
