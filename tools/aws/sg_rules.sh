# Helper for launch_gpu_eval.sh: decide which security-group inbound rules to keep.
# Sourced by launch_gpu_eval.sh and tools/aws/test_sg_rules.sh. Makes no AWS calls.

# classify_sg_rules MY_CIDR
#   Reads inbound rule lines on stdin, one rule per line, in the order
#   <rule-id> <protocol> <from-port> <to-port> <cidr-ipv4>
#   (the text output of describe-security-group-rules with the launcher's query).
#   Prints one line per rule: "keep <rule-id>" or "revoke <rule-id>".
#   Only "tcp 22 22 MY_CIDR" is kept. Every other rule is revoked.
#   Empty lines and "None" lines are skipped.
classify_sg_rules() {
  local my_cidr="$1"
  local rule_id protocol from_port to_port cidr extra
  # "|| [ -n "$rule_id" ]" also handles a last line without a newline.
  while read -r rule_id protocol from_port to_port cidr extra || [ -n "$rule_id" ]; do
    if [ -z "$rule_id" ] || [ "$rule_id" = "None" ]; then
      continue
    fi
    local is_match=1
    if [ "$protocol" != "tcp" ]; then
      is_match=0
    fi
    if [ "$from_port" != "22" ] || [ "$to_port" != "22" ]; then
      is_match=0
    fi
    if [ "$cidr" != "$my_cidr" ]; then
      is_match=0
    fi
    if [ -n "$extra" ]; then
      is_match=0
    fi
    if [ "$is_match" = 1 ]; then
      echo "keep $rule_id"
    else
      echo "revoke $rule_id"
    fi
  done
}
