# Reproducible environment for every experiment in this repository:
# Project A (prototype study), TF1 (thesis-faithful reproduction) and
# Project B (UCI HAR). See DOCKER.md for build and run commands.
#
# The image is built from a committed Git state, never from the working tree,
# so uncommitted edits cannot leak into a reproduction. Build a frozen state
# with --build-arg GIT_REF=<tag or commit>, for example project-a-v1.
#
# The UCI HAR archive is not in Git; Project B mounts it at run time.
FROM python:3.14.5-slim-bookworm

RUN apt-get update \
    && apt-get install --yes --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

COPY .git /tmp/source/.git
ARG GIT_REF=HEAD
RUN git clone --quiet --no-checkout /tmp/source /app \
    && git -C /app checkout --quiet --detach "$GIT_REF" \
    && rm -rf /tmp/source

WORKDIR /app
RUN pip install --no-cache-dir --root-user-action=ignore -r requirements.txt

# Cache the OpenML datasets so tests and analysis can run without network.
RUN python -c "from data_loader import load_standardized_dataset as load; [load(name) for name in ('iris', 'wine', 'glass', 'cancer')]"

CMD ["python", "run_all_tests.py"]
