#!/usr/bin/env bash
# Acceptance check of an *installed* ACTA (wheel or sdist), run outside the source tree: a scenario that must pass,
# one that must fail, the exit codes of run and recheck, and an HTML report. With a version argument it also checks
# that the import, the package metadata and that version agree. Usage: bash examples/smoke/check.sh [0.1.8]
set -u
here="$(cd "$(dirname "$0")" && pwd)"
work="$(mktemp -d)"
cd "$work" || exit 1

expect() {
  local want=$1; shift
  "$@" > out.txt 2>&1; local got=$?
  if [ "$got" != "$want" ]; then
    cat out.txt; echo "smoke: FAILED — '$*' exited $got, expected $want"; exit 1
  fi
}

if [ -n "${1:-}" ]; then
  expect 0 python -c "
import acta, importlib.metadata as m, pathlib, sys
want, tree = sys.argv[1], pathlib.Path(sys.argv[2]).resolve()
got = (acta.__version__, m.version('acta-audit'))
assert got == (want, want), f'versions {got}, expected {want}'
assert tree not in pathlib.Path(acta.__file__).resolve().parents, f'imported from the source tree: {acta.__file__}'
" "$1" "$here/../.."
fi
expect 0 acta run --agent "$here/agent.yaml" --scenarios "$here/pass" --json pass.json
expect 0 acta recheck --agent "$here/agent.yaml" --scenarios "$here/pass" --from-json pass.json
expect 1 acta run --agent "$here/agent.yaml" --scenarios "$here/fail" --json fail.json
expect 1 acta recheck --agent "$here/agent.yaml" --scenarios "$here/fail" --from-json fail.json
expect 0 acta report --json fail.json --html fail.html
test -s fail.html || { echo "smoke: FAILED — empty report"; exit 1; }
echo "smoke: ok ($work)"
