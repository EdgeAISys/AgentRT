#!/usr/bin/env bash
# Wait for the R1 main chain on this board to end, then start the top-up chain (stage T) once.
# Usage (on the board, returns at once):
#   cd ~/agentrt/tool-reasoning-framework-PTE && setsid nohup bash scripts/r1_wait_then_topup.sh 2 \
#     > ~/agentrt/logs/r1_topup_wait_spark2.log 2>&1 < /dev/null &
# Starts scripts/chain_r1_topup_spark<B>.sh only when BOTH hold:
#   - ~/agentrt/logs/r1_chain_spark<B>.log has an R1_CHAIN_END line it did not have when this
#     waiter started, and
#   - pgrep -f '^bash scripts/c' finds no chain process.
# Exits without starting anything if ~/agentrt/R1_STOP exists, if another waiter holds the lock,
# or after the board claim ends (2026-12-06 10:45).
set -uo pipefail
B="${1:?board 1|2}"
POLL_S="${R1_WAIT_POLL_S:-180}"
DEADLINE="2026-12-06 10:45"
cd ~/agentrt/tool-reasoning-framework-PTE || exit 1
LOG=~/agentrt/logs/r1_chain_spark${B}.log
TOPUP=scripts/chain_r1_topup_spark${B}.sh
log() { printf '[r1wait %s] %s\n' "$(date '+%m-%d %H:%M:%S')" "$*"; }

exec 9> ~/agentrt/r1_topup_wait_spark${B}.lock
flock -n 9 || { log "another waiter holds the lock; exit"; exit 0; }
[[ -f "$TOPUP" ]] || { log "missing $TOPUP; exit"; exit 1; }
n0=$(grep -c 'R1_CHAIN_END' "$LOG" 2>/dev/null); n0=${n0:-0}
log "waiter start (pid $$), board $B, baseline R1_CHAIN_END count $n0, poll ${POLL_S}s"

while :; do
  if [[ -f ~/agentrt/R1_STOP ]]; then log "found ~/agentrt/R1_STOP; exit without starting the top-up"; exit 0; fi
  if (( $(date +%s) > $(date -d "$DEADLINE" +%s) )); then log "board claim ended ($DEADLINE); exit"; exit 0; fi
  n=$(grep -c 'R1_CHAIN_END' "$LOG" 2>/dev/null); n=${n:-0}
  chains=$(pgrep -f '^bash scripts/c' | tr '\n' ' ')
  if (( n > n0 )) && [[ -z "$chains" ]]; then
    sleep 30   # let the ending chain's container cleanup settle, then re-check
    chains=$(pgrep -f '^bash scripts/c' | tr '\n' ' ')
    [[ -f ~/agentrt/R1_STOP ]] && { log "found ~/agentrt/R1_STOP; exit without starting the top-up"; exit 0; }
    if [[ -z "$chains" ]]; then
      log "main chain ended and no chain is running; starting $TOPUP (log $LOG)"
      setsid bash "$TOPUP" >> "$LOG" 2>&1 < /dev/null &
      log "top-up started (pid $!); waiter exits"
      exit 0
    fi
  fi
  sleep "$POLL_S"
done
