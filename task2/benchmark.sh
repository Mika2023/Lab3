#!/usr/bin/env bash
BIN=./task2
OUT=results.csv
PROCS="1 4 9"
SIZES="300 600 900"

echo "n,p,time_s,speedup,efficiency" > "$OUT"
printf "%-6s %-4s %-12s %-10s %-10s\n" "n" "p" "time_s" "speedup" "efficiency"

for n in $SIZES; do
  t1=""
  for p in $PROCS; do
    mpirun -np "$p" "$BIN" "$n" >/dev/null # прогрев

    t=$(for _ in 1 2 3 4 5; do
      mpirun -np "$p" "$BIN" "$n" | awk '/Cannon:/ {print $2}'
    done | sort -n | awk 'NR==3') # медиана

    [ "$p" -eq 1 ] && t1="$t"
    sp=$(awk "BEGIN {print $t1 / $t}")
    eff=$(awk "BEGIN {print ($t1 / $t) / $p}")

    echo "$n,$p,$t,$sp,$eff" | tee -a "$OUT"
  done
done