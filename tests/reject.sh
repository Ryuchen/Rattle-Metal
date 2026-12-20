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

reject() {
    status=0
    python3 compiler/scalar.py "$1" "$2" > .build/rejected.out 2> .build/rejected.log || status=$?
    if [ "$status" -ne 2 ] || [ -s .build/rejected.out ] || ! grep -Fq "$3" .build/rejected.log; then
        cat .build/rejected.log >&2
        exit 1
    fi
}
reject --ir tests/frontend/bad.rt 'invalid mismatched types'
reject --ir tests/frontend/unsupported.rt 'division requires a positive constant'
reject --check tests/frontend/wrong_contract.rt 'TacticRefused: in `path0-claim0`'
grep -Fq '`result` = 7' .build/rejected.log
sed 's/limit < 2048 { 1 }/limit < 2048 { 0 }/' tests/frontend/mask.rt > .build/bad_mask.rt
reject --emit-mask .build/bad_mask.rt 'TacticRefused: in `path1-claim2`'
sed 's@col / 4 == limit / 4 { 1 }@col / 4 == limit / 4 { 0 }@' tests/frontend/mask.rt > .build/bad_mask.rt
reject --emit-mask .build/bad_mask.rt 'TacticRefused: in `path2-claim3`'
echo 'PASS type error, variable division, false contract and broken mask rejected without output'
