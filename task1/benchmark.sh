#!/bin/bash

EXEC="./matvec"
N=${1:-4000}
PROCS=(1 2 4 6 8)
RUNS=5

if [ ! -f "$EXEC" ]; then
    echo "Исполняемый файл $EXEC не найден"
    exit 1
fi

declare -A avg_rows avg_cols avg_blocks
seq_total=0
seq_count=0

echo "Начинаем тестирование для n=$N ($RUNS запусков для каждого числа процессов)..."

for p in "${PROCS[@]}"; do
    sum_r=0
    sum_c=0
    sum_b=0

    for ((i=1; i<=RUNS; i++)); do
        out=$(mpirun --oversubscribe -np "$p" "$EXEC" "$N")
        if [ $? -ne 0 ]; then
            echo "Ошибка выполнения на p=$p (прогон $i):"
            echo "$out"
            exit 1
        fi

        t_seq=$(echo "$out" | grep "^Sequential:" | awk '{print $2}' | sed 's/,/./')
        t_r=$(echo "$out"   | grep "^Rows:"       | awk '{print $2}' | sed 's/,/./')
        t_c=$(echo "$out"   | grep "^Columns:"    | awk '{print $2}' | sed 's/,/./')
        t_b=$(echo "$out"   | grep "^Blocks:"     | awk '{print $2}' | sed 's/,/./')

        if [ -z "$t_r" ] || [ -z "$t_c" ] || [ -z "$t_b" ]; then
            echo "Не удалось распарсить вывод на p=$p:"
            echo "$out"
            exit 1
        fi

        seq_total=$(awk "BEGIN {print $seq_total + $t_seq}")
        seq_count=$((seq_count + 1))
        sum_r=$(awk "BEGIN {print $sum_r + $t_r}")
        sum_c=$(awk "BEGIN {print $sum_c + $t_c}")
        sum_b=$(awk "BEGIN {print $sum_b + $t_b}")
    done

    avg_rows[$p]=$(awk "BEGIN {printf \"%.6f\", $sum_r / $RUNS}")
    avg_cols[$p]=$(awk "BEGIN {printf \"%.6f\", $sum_c / $RUNS}")
    avg_blocks[$p]=$(awk "BEGIN {printf \"%.6f\", $sum_b / $RUNS}")
done

avg_seq=$(awk "BEGIN {printf \"%.6f\", $seq_total / $seq_count}")
echo "Среднее последовательное время (Sequential): $avg_seq с"

print_method_table() {
    local title="$1"
    declare -n times_ref="$2"
    local time_1="${times_ref[${PROCS[0]}]}"

    echo ""
    echo "=== Метод: $title (n = $N) ==="
    echo "--------------------------------------------------------------------------------"
    printf "%-10s | %-18s | %-15s | %-15s\n" "Процессы" "Среднее время (с)" "Ускорение (S)" "Эффективность (E)"
    echo "--------------------------------------------------------------------------------"

    for p in "${PROCS[@]}"; do
        local avg_t="${times_ref[$p]}"
        if [ "$p" -eq 1 ]; then
            local s="1.000000"
            local e="1.000000"
        else
            local s=$(awk "BEGIN {printf \"%.6f\", $time_1 / $avg_t}")
            local e=$(awk "BEGIN {printf \"%.6f\", $s / $p}")
        fi
        printf "%-10s | %-18s | %-15s | %-15s\n" "$p" "$avg_t" "$s" "$e"
    done
    echo "--------------------------------------------------------------------------------"
}

print_method_table "Rows" avg_rows
print_method_table "Columns" avg_cols
print_method_table "Blocks" avg_blocks