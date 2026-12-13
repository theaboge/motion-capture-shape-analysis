#!/bin/bash
# The three long runs, one after another, and the tests of the compiled DP. Each script stops if its result file
# exists already. About 30 to 60 minutes on 8 processes; the DP benchmark (bench_dp.py) is run on its own.
cd "$(dirname "$0")"
PY=../.venv/bin/python
export PYTHONDONTWRITEBYTECODE=1
for s in variants known dlruns; do
  echo "== $s $(date +%T)"; "$PY" $s.py 2>&1 | tail -3; echo "   exit ${PIPESTATUS[0]} $(date +%T)"
done
echo "== tests"; cd .. && .venv/bin/python -m pytest tests/test_dynamic_distance.py -q -p no:cacheprovider 2>&1 | tail -3
