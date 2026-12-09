#!/bin/sh
# Decode benchmark on the three prompts in bench/: 512 tokens each, thinking off, greedy.
# Each prompt runs REPEAT times in one process; runs after the first are the warm (server) numbers.
# usage: bench/run.sh [REPEAT]   (default 3)
set -e
cd "$(dirname "$0")/.."
make -s
REPEAT=${1:-3}
for p in prose code long; do
    printf '%-6s' "$p"
    MYNF_REPEAT=$REPEAT ./bin/mynf --chat -q -f bench/$p.txt -n 512 2>&1 >/dev/null |
        awk '/^prefill:/ { sub(/.*decode: /, ""); printf "  %s", $0 } /^speculative:/ { printf " [%s tok/cycle]", substr($(NF-1), 2) }'
    echo
done
