#!/usr/bin/env bash
# Self-test for classify_sg_rules (tools/aws/sg_rules.sh). Uses fake rule lines only; no AWS calls.
# Usage: bash tools/aws/test_sg_rules.sh   (exits 0 when every check passes)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/sg_rules.sh"

MY_CIDR="203.0.113.10/32"
TAB=$'\t'
FAILED=0

# check NAME INPUT EXPECTED
check() {
  local name="$1"
  local input="$2"
  local expected="$3"
  local actual
  actual="$(printf '%s' "$input" | classify_sg_rules "$MY_CIDR")"
  if [ "$actual" = "$expected" ]; then
    echo "ok   - $name"
  else
    echo "FAIL - $name"
    echo "  expected: [$expected]"
    echo "  actual:   [$actual]"
    FAILED=1
  fi
}

check "empty output" "" ""
check "None output" "None" ""
check "blank lines" $'\n\n' ""

check "only the matching rule (tabs, as AWS prints it)" \
  "sgr-a${TAB}tcp${TAB}22${TAB}22${TAB}203.0.113.10/32"$'\n' \
  "keep sgr-a"

check "last line without a newline" \
  "sgr-a${TAB}tcp${TAB}22${TAB}22${TAB}203.0.113.10/32" \
  "keep sgr-a"

check "no matching rule" \
  "sgr-b${TAB}tcp${TAB}22${TAB}22${TAB}198.51.100.7/32"$'\n' \
  "revoke sgr-b"

other_rules="sgr-a${TAB}tcp${TAB}22${TAB}22${TAB}203.0.113.10/32
sgr-b${TAB}tcp${TAB}22${TAB}22${TAB}198.51.100.7/32
sgr-c${TAB}tcp${TAB}22${TAB}22${TAB}203.0.113.1/32
sgr-d${TAB}tcp${TAB}22${TAB}22${TAB}203.0.113.0/24
sgr-e${TAB}tcp${TAB}0${TAB}65535${TAB}203.0.113.10/32
sgr-f${TAB}udp${TAB}22${TAB}22${TAB}203.0.113.10/32
sgr-g${TAB}-1${TAB}-1${TAB}-1${TAB}203.0.113.10/32
sgr-h${TAB}tcp${TAB}22${TAB}22${TAB}None
sgr-i${TAB}tcp${TAB}80${TAB}80${TAB}0.0.0.0/0
"
expected="keep sgr-a
revoke sgr-b
revoke sgr-c
revoke sgr-d
revoke sgr-e
revoke sgr-f
revoke sgr-g
revoke sgr-h
revoke sgr-i"
check "matching rule kept, every other rule revoked" "$other_rules" "$expected"

check "space separated input (dry-run placeholder)" \
  "<rule-id> tcp 22 22 203.0.113.10/32" \
  "keep <rule-id>"

check "extra field is not a match" \
  "sgr-a${TAB}tcp${TAB}22${TAB}22${TAB}203.0.113.10/32${TAB}x" \
  "revoke sgr-a"

if [ "$FAILED" = 1 ]; then
  echo "test_sg_rules: FAILED"
  exit 1
fi
echo "test_sg_rules: all checks passed"
