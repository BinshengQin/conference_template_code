#!/bin/bash

# --- 脚本配置 ---
# DATASETS=("amazon" "dblp" "livejournal")
DATASETS=("dblp" "livejournal")
# DATASETS=("livejournal")
# REMOVE_LIST=(20 50 100 200)
REMOVE_LIST=(100)
MODELS=("models/iteration_completer.py" "models/max_weight_completer.py" "models/weighted_cn_completer.py")
# MODEL_NAMES=("iter" "mwp" "wcn")
MODEL_NAMES=("SUMPWM" "MWM" "WCN")

# --- 脚本主逻辑 ---
echo "================================================="
echo "=== 开始批量运行所有模型的预测与评估任务... ==="
echo "================================================="

for dataset_prefix in "${DATASETS[@]}"; do
    echo -e "\n-------------------------------------------------\n>>> 正在处理数据集: $dataset_prefix <<<"
    for num_to_remove in "${REMOVE_LIST[@]}"; do
        echo -e "\n--- 开始处理挖边数量: $num_to_remove ---"
        
        # INPUT_GRAPH="../preprocessed_data/$dataset_prefix/training_graphs/graph_minus_${num_to_remove}_edges.txt"
        # TEST_SET_FILE="../preprocessed_data/$dataset_prefix/test_sets/graph_minus_${num_to_remove}_REMOVED.txt"

        # INPUT_GRAPH应为原始图
        # INPUT_GRAPH="./preprocessed_data/$dataset_prefix/training_graphs/graph_minus_${num_to_remove}_edges.txt"
        INPUT_GRAPH="./preprocessed_data/$dataset_prefix/base_files/${dataset_prefix}_weight_sorted.txt"
        TEST_SET_FILE="./preprocessed_data/$dataset_prefix/test_sets/graph_minus_${num_to_remove}_REMOVED.txt"
        
        if [ ! -f "$INPUT_GRAPH" ] || [ ! -f "$TEST_SET_FILE" ]; then
            echo "错误: 找不到输入文件 $INPUT_GRAPH 或 $TEST_SET_FILE，跳过..."
            continue
        fi

        declare -a PRED_FILES_FOR_EVAL
        
        for i in ${!MODELS[@]}; do
            MODEL_SCRIPT=${MODELS[$i]}
            MODEL_NAME=${MODEL_NAMES[$i]}
            # OUTPUT_FILE="../prediction_results/$dataset_prefix/${MODEL_NAME}_minus_${num_to_remove}.txt"
            # OUTPUT_FILE="./prediction_results/$dataset_prefix/${MODEL_NAME}_minus_${num_to_remove}.txt"
            OUTPUT_FILE="./prediction_results/$dataset_prefix/${MODEL_NAME}.txt"
            PRED_FILES_FOR_EVAL+=("$OUTPUT_FILE")
            
            echo ""
            echo "-> 检查任务: 模型 [${MODEL_NAME}] on [${dataset_prefix}, minus ${num_to_remove}]"
            
            if [ -s "$OUTPUT_FILE" ]; then
                echo "   文件已存在且不为空，跳过运行。"
            else
                echo "   开始运行..."
                echo "   开始时间: $(date)"
                
                # 【核心修改】为模型脚本传递 --test-set 参数
                python "$MODEL_SCRIPT" \
                    --input "$INPUT_GRAPH" \
                    --output "$OUTPUT_FILE" \
                    --test-set "$TEST_SET_FILE"
                
                echo "   结束时间: $(date)"
                echo "   模型 [${MODEL_NAME}] 运行完成。"
            fi
        done
        
        echo -e "\n--- 【评估阶段】开始评估挖边 $num_to_remove 的结果 ---"
        
        # OUTPUT_PLOT="../evaluation_outputs/$dataset_prefix/result_minus_${num_to_remove}.png"
        # OUTPUT_METRICS="../evaluation_outputs/$dataset_prefix/metrics_minus_${num_to_remove}.txt"

        OUTPUT_PLOT="./evaluation_outputs/$dataset_prefix/result_minus_${num_to_remove}.png"
        OUTPUT_METRICS="./evaluation_outputs/$dataset_prefix/metrics_minus_${num_to_remove}.txt"
        
        if [ -f "$OUTPUT_PLOT" ] && [ -f "$OUTPUT_METRICS" ]; then
            echo "   评估结果文件已存在，跳过评估。"
        else
            echo "   开始评估..."
            python evaluation/evaluate_multi_predictions.py \
                "${PRED_FILES_FOR_EVAL[@]}" \
                --true-file "$TEST_SET_FILE" \
                --output-plot "$OUTPUT_PLOT" \
                --output-metrics "$OUTPUT_METRICS"
        fi
    done
    echo -e "\n>>> 数据集 $dataset_prefix 处理完毕 <<<"
done

echo -e "\n=================================================\n✅✅✅ 所有任务检查/执行完毕！ ✅✅✅"