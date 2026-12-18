#!/bin/bash

EXEC="./task3"
INPUT="big_input.txt"
OUTPUT="output.csv"
TEND="31536000"
DT="86400"
PROCS=(1 2 4 6 8)
RUNS=5

if [ ! -f "$EXEC" ]; then
    echo "Исполняемый файл $EXEC не найден"
    exit 1
fi

if [ ! -f "$INPUT" ]; then
    echo "Файл с входящими данными $INPUT не найден"
    exit 1
fi

echo "Начинаем тестирование ($RUNS запусков для каждого числа процессов)..."
echo "--------------------------------------------------------------------------------"
printf "%-10s | %-18s | %-15s | %-15s\n" "Процессы" "Среднее время (с)" "Ускорение (S)" "Эффективность (E)"
echo "--------------------------------------------------------------------------------"

time_1=0

for p in "${PROCS[@]}"; do
    total_time=0

    for ((i=1; i<=RUNS; i++)); do
        time_val=$(mpirun --oversubscribe -np "$p" "$EXEC" "$TEND" "$DT" "$INPUT" "$OUTPUT" \
            | grep "Затраченное время выполнения: " \
            | awk '{print $4}' \
            | sed 's/,/./')

        if [ -z "$time_val" ]; then
            echo "Ошибка: не удалось получить время выполнения для p=$p (запуск $i)"
            exit 1
        fi

        total_time=$(awk "BEGIN {print $total_time + $time_val}")
    done

    avg_time=$(awk "BEGIN {printf \"%.6f\", $total_time / $RUNS}")

    if [ "$p" -eq 1 ]; then
        time_1=$avg_time
        speedup=1.000000
        efficiency=1.000000
    else
        speedup=$(awk "BEGIN {printf \"%.6f\", $time_1 / $avg_time}")
        efficiency=$(awk "BEGIN {printf \"%.6f\", $speedup / $p}")
    fi

    printf "%-10s | %-18s | %-15s | %-15s\n" "$p" "$avg_time" "$speedup" "$efficiency"
done

echo "--------------------------------------------------------------------------------"