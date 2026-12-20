#!/bin/sh
set -eu
mkdir -p .build/negative/src
cp proofs/antt-project.json .build/negative/
sed 's/lane < 4/lane ≤ 4/' proofs/src/Qsa.antt > .build/negative/src/Lib.antt
status=0
.local/antt check --no-cache .build/negative/src >.build/negative.log 2>&1 || status=$?
if [ "$status" -ne 1 ] || ! grep -q 'TacticRefused: in `block_write`.*`lane` = 4,' .build/negative.log; then
    cat .build/negative.log >&2
    echo "Expected a proof refusal for block_write with lane = 4" >&2
    exit 1
fi
echo "PASS QSA negative control: lane <= 4 refused"
