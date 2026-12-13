#!/usr/bin/env bash
# Usage: wait_ready.sh <logfile>   Waits for vLLM on :8000, or reports a failure in the log.
log="$1"
for i in $(seq 1 110); do
  if curl -sf localhost:8000/v1/models >/dev/null; then echo "READY after $((i*5))s"; break; fi
  if grep -q -E "Traceback|EngineCore failed|Error:" "$log"; then echo FAILED; break; fi
  sleep 5
done
tail -4 "$log"
