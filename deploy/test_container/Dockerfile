# The lock-exact Linux test container for the release L4 (A26, owner ruling 2026-12-19). Not a deploy target.
#
# The host suites ran on conda Python 3.10 on Windows, where most locked packages differ, so a defect that only the
# locked versions show passed every host run. This image is the Space's Python 3.12 base, pinned by the same digest,
# with requirements.lock.txt installed from its hashes, plus the test tools, which only this image carries. No source
# is copied in: run_l4.sh clones the commit under test from a read-only mount of the history, so git, the history and
# reports/ reach the tests and never an image that ships.
#
#   docker build -f deploy/test_container/Dockerfile -t mao-l4-test .
#   docker run --rm -v <bare repo>:/repo.git:ro -v <data>:/data:ro -v <out>:/out -e HEAD_SHA=<commit> mao-l4-test
FROM python:3.12.16-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.lock.txt /lock/requirements.lock.txt
COPY deploy/test_container/requirements-test.txt /lock/requirements-test.txt
COPY deploy/test_container/run_l4.sh /usr/local/bin/run_l4.sh
COPY scripts/check_lock_exact.py /lock/check_lock_exact.py

# The runtime exactly as locked, then the test tools from their own hashes with the lock as a constraint, so no tool
# moves a locked package.
RUN pip install --no-cache-dir --require-hashes --only-binary :all: -r /lock/requirements.lock.txt \
    && python /lock/check_lock_exact.py --constraints /lock/requirements.lock.txt > /lock/constraints.txt \
    && pip install --no-cache-dir --require-hashes --only-binary :all: -c /lock/constraints.txt -r /lock/requirements-test.txt \
    && chmod 0555 /usr/local/bin/run_l4.sh \
    && useradd --create-home --uid 1000 user

USER user
WORKDIR /home/user
CMD ["run_l4.sh"]
