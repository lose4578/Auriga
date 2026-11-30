# Auriga RoboColiseum hosted agent (robocoliseum.ai submission) behind the host-file guard.
#
# Build context: the directory written by deploy/robocoliseum-hosted/prepare_context.sh (README.md):
#   auriga-sub/          scripts/rc2_submission_tree.py --out export (SUBMISSION_TREE.json, no HARNESS_PRIVATE)
#   genie-policy-root/   scripts/rc2_submission_tree.py --native-out (app/robot_cfg, utils/IK-SDK, task-name presets)
#   official-scripts/    the official challenge-route-inference/scripts (*.py, requirements.txt)
#   site-packages/       the Auriga environment's dependencies (lock file + websockets 15 + ik_solver, CPU only)
#   entrypoint.sh
# The image holds no Genie checkout, no run history, no credentials and no Auriga install: the agent and its
# episodes run from the export at /opt/auriga (cwd), so the only Auriga tree on the filesystem is the verified one.
# The job state file and the model key are mounted at run time (/job), never baked in.
FROM python:3.12-slim

ARG AURIGA_REV=unknown
LABEL org.opencontainers.image.title="auriga-robocoliseum-hosted" \
      org.opencontainers.image.revision="${AURIGA_REV}" \
      org.opencontainers.image.description="Auriga hosted agent for robocoliseum.ai jobs (--host-file-guard)"

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1

# Dependencies: the site-packages of the pinned Auriga environment (requirements.lock.txt + websockets 15 +
# ik_solver, cp312), copied by prepare_context.sh without the editable Auriga install (its finder points at a
# host checkout), pip, wheel and bytecode. The Auriga package itself is deliberately not installed: a copy in
# site-packages would be a second, unverified Auriga tree. prepare_context.sh checks the copy against the lock.
COPY site-packages/ /usr/local/lib/python3.12/site-packages/
RUN python -c "import aiohttp, codex_cli_bin, cv2, ik_solver, jsonschema, msgpack, numpy, openai_codex, PIL, scipy, websockets" \
 && pip uninstall -y pip && rm -rf /root/.cache

COPY auriga-sub/ /opt/auriga/
COPY genie-policy-root/ /opt/genie-policy-root/
COPY official-scripts/ /opt/official-scripts/
COPY entrypoint.sh /usr/local/bin/auriga-hosted
# Bytecode of the listed sources is allowed in the export (the guard ignores it); compiling here keeps episode
# start-up fast, since the tree is read-only for the runtime user.
RUN python -m compileall -q /opt/auriga/auriga \
 && chmod -R a+rX,go-w /opt/auriga /opt/genie-policy-root /opt/official-scripts \
 && chmod 0755 /usr/local/bin/auriga-hosted \
 && mkdir -p /home/auriga /runs /job /ids /replay && chmod 1777 /home/auriga /runs /job /ids /replay

# Run as the host user that owns the mounted /job files (docker run --user "$(id -u):$(id -g)"): the agent
# closes them (mode 0) while it runs, and a root process would read them regardless of their mode.
ENV HOME=/home/auriga
WORKDIR /opt/auriga
ENTRYPOINT ["/usr/local/bin/auriga-hosted"]
CMD ["agent"]
