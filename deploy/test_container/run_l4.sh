#!/bin/sh
# The release L4 in the lock-exact test container (A26). Clones HEAD_SHA from the read-only history at /repo.git,
# adds the two untracked data files from /data, fails first if any installed version differs from the lock, then runs
# the whole suite with the network guard on. Writes /out/l4.log's junit beside it; the pass rule is the owner's:
# 0 failed and 0 GUARD TRIPPED in the full log.
set -eu
: "${HEAD_SHA:?set HEAD_SHA to the commit under test}"
# The mount belongs to another user id; trust it in this container's own git config only.
git config --global --add safe.directory /repo.git
git clone -q /repo.git /home/user/work
cd /home/user/work
git checkout -q "$HEAD_SHA"
echo "commit $(git rev-parse HEAD)"
cp /data/golden_dataset.json mao/data/golden_dataset.json
mkdir -p build/corpus_v1 && cp /data/provenance.json build/corpus_v1/provenance.json
python --version
python scripts/check_lock_exact.py requirements.lock.txt || exit 4
exec python -m pytest -p scripts.w8_repro.pytest_guard -q -p no:cacheprovider -rfE --junitxml=/out/l4.xml
