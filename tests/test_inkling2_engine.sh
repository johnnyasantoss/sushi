#!/bin/bash
# sushi-test: tier=live boot=own
# test_inkling2_engine.sh — the Inkling-2-Mini engine's serve contract.
#
#   1. LOAD — the pack boots as inkling2_loop: the trunk binds (24 real layers,
#      48 loop-expanded visits), the unindexed mtp.safetensors sidecar binds the
#      head, MTP is forced on, and the arch warm runs two draft rounds.
#   2. GREEDY — a temp-0 chat answers with a non-empty reply (reasoning and/or
#      content; inkling's template splits them).
#   3. EQUIVALENCE — the same request with enable_mtp:false on the SAME boot is
#      byte-identical to the default: the speculative round's verify equals serial
#      decode (the step-7 contract; the France prompt is a near-tie stress, the
#      tie that diverged before the sequence-offset fix).
#   4. ENGAGEMENT + FLOOR — the log carries [spec-stats] mode=mtp with attempts > 0
#      and the best avg_per_round >= 0.5: a structurally broken head engages but
#      accepts ~0, so output equality alone is not enough (the
#      tests/test_mtp_equivalence.sh lesson).
#
# Pack: SUSHI_TEST_PACK_INKLING2 overrides the default grant-ai EXL3-4bpw.

set -u
. "$(dirname "$0")/lib/boot.sh"

MODEL=$(sushi_pack inkling2) || exit $?

PROMPT="What is France's capital? Answer in one sentence."
MAX_TOKENS=48
PASS=0
FAIL=0

ok() { PASS=$((PASS + 1)); echo "  ok: $1"; }
no() { FAIL=$((FAIL + 1)); echo "  FAIL: $1"; }

trap 'sushi_stop 0' EXIT

# --no-drafter: a pack shipping its own drafter/ would outrank the MTP head here.
# --prefix-cache-entries 0: byte-stable greedy needs the cache off (a warm restore
# re-runs a recurrence in a different block size and flips near-tie argmaxes).
sushi_boot inkling2 "$MODEL" --no-drafter --prefix-cache-entries 0 --log-level info || exit $?
LOG="$SUSHI_LOG"
PORT="$SUSHI_PORT"

# ── 1. load ──
grep -q "\[inkling2\] trunk bound" "$LOG" && ok "trunk bound" || no "trunk bound line missing"
grep -q "\[inkling2\] MTP head bound" "$LOG" && ok "MTP head bound" || no "MTP head bound line missing"
# The planner starts whether MTP came from --mtp or model-settings.json (the pinned
# pack's file carries mtp:true), so assert its own line, not the flag's.
grep -q "\[mtp\] depth range" "$LOG" && ok "mtp planner active" || no "mtp planner line missing"
grep -q "\[inkling2\] MTP head warmed" "$LOG" && ok "head warmed two draft rounds" || no "head warm line missing"

# ── the reply, reasoning and content joined by \x01 ──
chat() { # $1: extra JSON fields ("" or enable_mtp:false), echoed for curl
    curl -s "http://127.0.0.1:$PORT/v1/chat/completions" -H 'Content-Type: application/json' -d "{
        $1\"model\":\"default\",\"stream\":false,\"temperature\":0,\"max_tokens\":$MAX_TOKENS,
        \"messages\":[{\"role\":\"user\",\"content\":\"$PROMPT\"}]}" |
        python3 -c "
import json, sys
m = json.load(sys.stdin)['choices'][0]['message']
print((m.get('reasoning_content') or '') + '\x01' + (m.get('content') or ''), end='')"
}

MTP_OUT=$(chat "")
SER_OUT=$(chat '"enable_mtp":false,')

# ── 2. a non-empty reply ──
if [ "$MTP_OUT" != $'\x01' ]; then
    ok "greedy reply is non-empty"
else
    no "greedy reply is empty"
fi

# ── 3. equivalence: MTP == serial on the same boot ──
if [ "$MTP_OUT" = "$SER_OUT" ]; then
    ok "byte-identical to enable_mtp:false"
else
    no "MTP output diverged from serial"
    printf '    serial: %s\n    mtp:    %s\n' "$SER_OUT" "$MTP_OUT"
fi

# ── 4. engagement + acceptance floor ──
if grep -q 'mode=mtp attempts=[1-9]' "$LOG"; then
    ok "spec rounds engaged (mode=mtp attempts>0)"
else
    no "no engaged [spec-stats] mode=mtp line"
fi
BEST=$(grep -o 'avg_per_round=[0-9.]*' "$LOG" | cut -d= -f2 | sort -n | tail -1)
if python3 -c "import sys; sys.exit(0 if float('${BEST:-0}') >= 0.5 else 1)"; then
    ok "acceptance floor: avg_per_round=$BEST >= 0.5"
else
    no "acceptance floor: best avg_per_round=${BEST:-none} < 0.5 (broken head engages but accepts ~0)"
fi

echo
printf 'RESULT: %d passed, %d failed\n' "$PASS" "$FAIL"
[ "$FAIL" -eq 0 ]
