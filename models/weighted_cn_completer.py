# weighted_cn_completer.py
import argparse
import sys
from collections import defaultdict
import time
import numpy as np

def load_graph(filename):
    """从文件加载图数据到邻接表。"""
    adj_matrix = defaultdict(dict)
    nodes = set()
    with open(filename, 'r') as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith('#'):
                u, v, w = map(float, line.split(','))
                u, v = int(u), int(v)
                adj_matrix[u][v] = w
                adj_matrix[v][u] = w
                nodes.add(u)
                nodes.add(v)
    print(f"图加载完成: {len(nodes)} 个节点, {sum(len(adj) for adj in adj_matrix.values()) // 2} 条边")
    return adj_matrix

def load_target_pairs(filename):
    """从测试集文件加载需要预测的节点对。"""
    pairs = []
    with open(filename, 'r') as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith('#'):
                u, v, _ = map(float, line.split(','))
                pairs.append((int(u), int(v)))
    print(f"加载了 {len(pairs)} 对目标节点进行预测。")
    return pairs

def main():
    parser = argparse.ArgumentParser(description="使用权重化共同邻居(WCN)算法预测指定边的权重。")
    parser.add_argument('--input', required=True, help="输入的训练图文件。")
    parser.add_argument('--output', required=True, help="保存预测结果的输出文件。")
    parser.add_argument('--test-set', required=True, help="包含待预测节点对的测试集文件。")
    args = parser.parse_args()

    # --- 主流程 ---
    start_time = time.time()
    graph = load_graph(args.input)
    target_pairs = load_target_pairs(args.test_set)
    
    predictions = []
    print("\n开始对测试集中的边进行预测 (WCN)...")
    # for i, (u, v) in enumerate(target_pairs):
    #     neighbors_u = set(graph.get(u, {}).keys())
    #     neighbors_v = set(graph.get(v, {}).keys())
    #     common_neighbors = neighbors_u & neighbors_v
        
    #     if not common_neighbors: continue

    #     weight = sum(graph[u][c] * graph[v][c] for c in common_neighbors)
    #     if weight > 0:
    #         predictions.append((u, v, weight))
        
    #     if (i + 1) % 10 == 0 or (i + 1) == len(target_pairs):
    #         print(f"  进度: {i + 1} / {len(target_pairs)} 对节点处理完成。")
    for i, (u, v) in enumerate(target_pairs):
        # 临时保存并移除 u<->v 的直接边（如果存在），以免直接边影响共同邻居权重计算
        orig_uv = None
        orig_vu = None
        if v in graph.get(u, {}):
            orig_uv = graph[u].pop(v)
        if u in graph.get(v, {}):
            orig_vu = graph[v].pop(u)

        try:
            neighbors_u = set(graph.get(u, {}).keys())
            neighbors_v = set(graph.get(v, {}).keys())
            common_neighbors = neighbors_u & neighbors_v
            
            if not common_neighbors:
                weight = 0.0
            else:
                weight = sum(graph[u][c] * graph[v][c] for c in common_neighbors)
        finally:
            if orig_uv is not None:
                graph[u][v] = orig_uv
            if orig_vu is not None:
                graph[v][u] = orig_vu

        if weight > 0:
            predictions.append((u, v, weight))
        
        if (i + 1) % 10 == 0 or (i + 1) == len(target_pairs):
            print(f"  进度: {i + 1} / {len(target_pairs)} 对节点处理完成。")

    # print("orig predictions:")
    # for pred in predictions:
    #     print(pred)

    # # 归一化
    # if predictions:
    #     raw_weights = np.array([w for _, _, w in predictions])
    #     max_weight = np.max(raw_weights)
    #     if max_weight > 0:
    #         final_predictions = [(u, v, w / max_weight) for u, v, w in predictions]
    #     else:
    #         final_predictions = predictions
    # else:
    #     final_predictions = []

    # 归一化
    # if predictions:
    #     # 将大于等于 1 的权重截断为 1，保持小于 1 的权重不变
    #     final_predictions = [(u, v, 1.0 if w >= 1.0 else w) for u, v, w in predictions]
    # else:
    #     final_predictions = []

    final_predictions = predictions

    # 保存结果
    with open(args.output, 'w') as f:
        for u, v, w in final_predictions:
            f.write(f"{u},{v},{w:.6f}#\n")

    end_time = time.time()
    print(f"\n✅ 预测完成！共生成 {len(final_predictions)} 条预测边。")
    print(f"   结果已保存到: {args.output}")
    print(f"   总耗时: {end_time - start_time:.2f} 秒。")

if __name__ == "__main__":
    main()