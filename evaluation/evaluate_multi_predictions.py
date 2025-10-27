# evaluate_multi_predictions.py (命令行参数增强版)

import argparse
import sys
import os
import numpy as np
import matplotlib
matplotlib.use('Agg') # <-- 【重要】在服务器上运行时，添加此行以使用非GUI后端
import matplotlib.pyplot as plt
from scipy.stats import pearsonr

# ... (所有函数定义 load_true_weights, evaluate_model_predictions, 等保持不变) ...
def load_true_weights(true_edges_file):
    true_weights = {}
    with open(true_edges_file, 'r') as f:
        # 假设真实权重文件有表头
        next(f, None)
        for line in f:
            try:
                u, v, w = line.strip().split(',')
                u, v = int(u), int(v)
                if u > v: u, v = v, u
                true_weights[(u, v)] = float(w)
            except (ValueError, IndexError):
                continue
    print(f"成功从 '{true_edges_file}' 加载 {len(true_weights)} 条真实边。")
    return true_weights

def evaluate_model_predictions(prediction_file, true_weights_map):
    squared_errors, absolute_errors, plot_data = [], [], []
    with open(prediction_file, 'r') as f:
        # 假设预测文件没有表头，如果你的模型输出有表头，请取消下面一行的注释
        # next(f, None)
        for line in f:
            line = line.strip()
            if not line.endswith('#'): continue
            line = line.rstrip('#')
            try:
                u, v, w_pred_str = line.split(',')
                u, v = int(u), int(v)
                w_pred = float(w_pred_str)
                if u > v: u, v = v, u
                if (u, v) in true_weights_map:
                    w_true = true_weights_map[(u, v)]
                    error = w_pred - w_true
                    squared_errors.append(error ** 2)
                    absolute_errors.append(abs(error))
                    plot_data.append((w_true, w_pred))
            except (ValueError, IndexError):
                continue
    if not squared_errors:
        print(f"错误：在文件 '{prediction_file}' 中没有找到任何可以评估的有效预测边。")
        return None, None, None, None
    mse, mae = np.mean(squared_errors), np.mean(absolute_errors)
    true_vals, pred_vals = [p[0] for p in plot_data], [p[1] for p in plot_data]
    pcc = pearsonr(true_vals, pred_vals)[0] if len(true_vals) > 1 else np.nan
    return mse, mae, pcc, plot_data
# ... (plot_combined_results 和 write_metrics_summary 函数保持不变) ...
def plot_combined_results(all_plot_data, prediction_files, output_filename, title="Combined Prediction Performance"):
    colors = ['blue', 'green', 'red', 'purple']
    plt.figure(figsize=(12, 12))
    all_true_vals, all_pred_vals = [], []
    for i, data in enumerate(all_plot_data):
        if not data: continue
        # true_vals = [item[0] for item in data]
        # pred_vals = [item[1] for item in data]
        # 过滤掉 predicted > 4 的点，不在图中绘制
        filtered = [(t, p) for (t, p) in data if p <= 4.0]
        if not filtered:
            continue
        true_vals = [item[0] for item in filtered]
        pred_vals = [item[1] for item in filtered]
        all_true_vals.extend(true_vals)
        all_pred_vals.extend(pred_vals)
        file_label = os.path.basename(prediction_files[i]).split('.')[0]
        plt.scatter(true_vals, pred_vals, alpha=0.4, color=colors[i % len(colors)], label=file_label, s=20)
    if all_true_vals and all_pred_vals:
        lims = [np.min([min(all_true_vals), min(all_pred_vals)]), np.max([max(all_true_vals), max(all_pred_vals)])]
        lims[0], lims[1] = lims[0] - 0.1 * abs(lims[0]), lims[1] + 0.1 * abs(lims[1])
        plt.plot(lims, lims, 'k--', alpha=0.75, zorder=0, label='Perfect Prediction (y=x)')
    plt.xlabel("True Weights", fontsize=14); plt.ylabel("Predicted Weights", fontsize=14)
    plt.title(title, fontsize=16); plt.legend(fontsize=16); plt.grid(True)
    plt.axis('equal'); plt.tight_layout() 
    # plt.savefig(output_filename)
    pdf_path = os.path.splitext(output_filename)[0] + '.pdf'
    plt.savefig(pdf_path, format='pdf')
    # print(f"\n组合评估结果图已保存到: {output_filename}"); plt.close()
    print(f"\n组合评估结果图已保存到: {pdf_path}")
    plt.close()

def write_metrics_summary(all_metrics, output_filename):
    with open(output_filename, 'w') as f:
        f.write("PredictionFile,MSE,MAE,PCC\n")
        for metrics in all_metrics:
            filename = os.path.basename(metrics['file'])
            f.write(f"{filename},{metrics['mse']:.6f},{metrics['mae']:.6f},{metrics['pcc']:.6f}\n")
    print(f"评估指标汇总已保存到: {output_filename}")

# --- 主程序 ---
if __name__ == "__main__":
    # 【核心修改】使用 argparse 来处理更灵活的参数
    parser = argparse.ArgumentParser(description="评估并对比多个模型的预测结果。")
    parser.add_argument('prediction_files', nargs='+', help="一个或多个预测文件名。")
    parser.add_argument('--true-file', required=True, help="包含真实权重的“标准答案”文件。")
    parser.add_argument('--output-plot', required=True, help="输出的组合图文件名 (.pdf)。")
    parser.add_argument('--output-metrics', required=True, help="输出的指标汇总文件名 (.txt)。")
    args = parser.parse_args()
    
    # 从参数中获取文件列表
    prediction_files = args.prediction_files
    true_edges_file = args.true_file
    output_plot_file = args.output_plot
    output_metrics_file = args.output_metrics

    # 1. 加载真实权重
    true_weights = load_true_weights(true_edges_file)
    if not true_weights:
        print("错误：无法加载真实权重数据，程序终止。"); sys.exit(1)

    all_plot_data, all_metrics_data = [], []

    # 2. 循环评估每个预测文件
    for pred_file in prediction_files:
        print(f"\n--- 开始评估 {pred_file} ---")
        mse, mae, pcc, plot_data = evaluate_model_predictions(pred_file, true_weights)
        if mse is not None:
            print(f"评估结果: MSE={mse:.6f}, MAE={mae:.6f}, PCC={pcc:.6f} (基于 {len(plot_data)} 条边)")
            all_plot_data.append(plot_data)
            all_metrics_data.append({'file': pred_file, 'mse': mse, 'mae': mae, 'pcc': pcc})
        else:
            print(f"文件 '{pred_file}' 评估失败，已跳过。"); all_plot_data.append([])

    # 3. 绘图和写入文件
    if any(all_plot_data):
        title = f"Prediction Performance on {os.path.basename(os.path.dirname(true_edges_file))}"
        plot_combined_results(all_plot_data, prediction_files, output_plot_file, title)
        write_metrics_summary(all_metrics_data, output_metrics_file)
    else:
        print("\n所有预测文件均未找到有效数据，无法生成图表和指标文件。")

    print("\n--- 所有评估完成 ---")