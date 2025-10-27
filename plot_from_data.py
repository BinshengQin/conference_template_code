# plot_from_data.py (本地端版本)

import sys
import numpy as np
import matplotlib.pyplot as plt

def plot_from_data_file(data_file):
    """
    从数据文件中读取数据和指标，并生成散点图。
    """
    metrics = {}
    plot_data = []
    
    # --- 读取文件 ---
    try:
        with open(data_file, 'r') as f:
            for line in f:
                line = line.strip()
                if not line: continue
                
                # 解析指标行
                if line.startswith('#'):
                    key, val = line[1:].split(':')
                    metrics[key.strip().lower()] = float(val.strip())
                # 解析数据行
                else:
                    if line.startswith("true_weight"): continue # 跳过表头
                    parts = line.split(',')
                    if len(parts) == 2:
                        plot_data.append((float(parts[0]), float(parts[1])))
    except FileNotFoundError:
        print(f"错误: 找不到数据文件 '{data_file}'")
        sys.exit(1)
    except Exception as e:
        print(f"读取文件时出错: {e}")
        sys.exit(1)

    if not plot_data:
        print("数据文件中没有有效的数据点，无法绘图。")
        return

    # --- 开始绘图 ---
    true_vals = [item[0] for item in plot_data]
    pred_vals = [item[1] for item in plot_data]

    plt.figure(figsize=(10, 10))
    plt.scatter(true_vals, pred_vals, alpha=0.5, label='Predicted vs. True')

    lims = [
        np.min([plt.xlim(), plt.ylim()]),
        np.max([plt.xlim(), plt.ylim()]),
    ]
    plt.plot(lims, lims, 'r--', alpha=0.75, zorder=0, label='Perfect Prediction (y=x)')

    plt.xlabel("True Weights", fontsize=14)
    plt.ylabel("Predicted Weights", fontsize=14)
    
    # 从文件名生成标题
    base_name = data_file.replace('_plot_data.txt', '')
    plt.title(f"Prediction Performance for\n{base_name}", fontsize=16)

    # 从文件中读取的指标创建文本框
    stats_text = (
        f"MSE = {metrics.get('mse', 'N/A'):.4f}\n"
        f"MAE = {metrics.get('mae', 'N/A'):.4f}\n"
        f"PCC = {metrics.get('pcc', 'N/A'):.4f}"
    )
    plt.text(0.05, 0.95, stats_text,
             transform=plt.gca().transAxes,
             fontsize=12, verticalalignment='top',
             bbox=dict(boxstyle='round,pad=0.5', fc='yellow', alpha=0.5))

    plt.legend()
    plt.grid(True)
    plt.axis('equal')
    plt.tight_layout()
    
    output_filename = f"{base_name}_evaluation.png"
    plt.savefig(output_filename)
    print(f"评估结果图已保存到: {output_filename}")
    plt.show() # 在本地直接显示图像

# --- 主程序 (本地端) ---
if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("用法: python plot_from_data.py <绘图数据文件>")
        sys.exit(1)
    
    data_file_to_plot = sys.argv[1]
    plot_from_data_file(data_file_to_plot)