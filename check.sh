#!/bin/sh
# Check the recorded results and the independent small-instance tests.
set -eu
cd "$(dirname "$0")"
sh reproduce.sh --check
for test in repair-test grouped-test witness-check prefix-check; do
    node "tests/$test.js"
done
