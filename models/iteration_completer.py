# iteration_completer.py
import argparse
import sys
import numpy as np
from collections import defaultdict, deque
import time

def load_graph(filename):
    """从文件加载图数据到邻接表。"""
    graph = defaultdict(dict)
    nodes = set()
    with open(filename, 'r') as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith('#'):
                u, v, w = map(float, line.split(','))
                u, v = int(u), int(v)
                graph[u][v] = w
                graph[v][u] = w
                nodes.add(u)
                nodes.add(v)
    print(f"图加载完成: {len(nodes)} 个节点, {sum(len(adj) for adj in graph.values()) // 2} 条边")
    return graph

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

# def find_all_paths_bfs(graph, start, end, max_length):
#     """使用BFS找到所有长度不超过max_length的路径。"""
#     if start == end: return []
#     paths = []
#     queue = deque([(start, [start], 1.0)])  # (current, path, path_product_weight)
#     while queue:
#         current, path, weight_prod = queue.popleft()
#         if len(path) - 1 >= max_length: continue
#         for neighbor, weight in graph.get(current, {}).items():
#             if neighbor not in path:
#                 if neighbor == end:
#                     paths.append((path + [neighbor], weight_prod * weight))
#                 else:
#                     queue.append((neighbor, path + [neighbor], weight_prod * weight))
    
#     # for path, weight_prod in paths:
#     #     print(f"路径: {'->'.join(map(str, path))}, 权重积: {weight_prod}")
#     # print()
#     print(f"节点间有{len(paths)}条路径（长度不超过{max_length}）。")

#     return paths

def find_all_paths_bfs(graph, start, end, alpha, max_length):
    """使用BFS找到所有长度不超过max_length的路径。"""
    if start == end: return 0.0
    total_weight = 0.0
    path_num = 0
    queue = deque([(start, [start], 1.0)])  # (current, path, path_product_weight)
    while queue:
        current, path, weight_prod = queue.popleft()
        if len(path) - 1 >= max_length: continue
        for neighbor, weight in graph.get(current, {}).items():
            if neighbor not in path:
                if neighbor == end:
                    total_weight += (alpha ** (len(path))) * (weight_prod * weight)
                    path_num += 1
                else:
                    queue.append((neighbor, path + [neighbor], weight_prod * weight))
                    if sys.getsizeof(queue) / 1024 ** 3 > 10:
                        print(f"警告：queue占用内存超过10GB，queue大小{len(queue)}，所占内存{sys.getsizeof(queue) / 1024 ** 3}GB")
    
    # for path, weight_prod in paths:
    #     print(f"路径: {'->'.join(map(str, path))}, 权重积: {weight_prod}")
    # print()
    print(f"queue最终元素数量为{len(queue)},所占内存为{sys.getsizeof(queue) / 1024 ** 3}GB")
    print(f"节点{start}到{end}间路径数量为{path_num}。")
    print(f"节点{start}到{end}间路径权重和为{total_weight}）。")

    return total_weight

def calculate_path_weight(graph, u, v, alpha, max_length):
    """计算节点u到v的路径权重总和。"""
    total = find_all_paths_bfs(graph, u, v, alpha, max_length)
    return total


# def calculate_path_weight(graph, u, v, alpha, max_length):
#     """计算节点u到v的路径权重总和。"""
#     paths = find_all_paths_bfs(graph, u, v, max_length)
#     if not paths: return 0.0
#     return sum((alpha ** (len(path) - 1)) * weight_prod for path, weight_prod in paths)

def main():
    parser = argparse.ArgumentParser(description="使用迭代路径权重算法预测指定边的权重。")
    parser.add_argument('--input', required=True, help="输入的训练图文件。")
    parser.add_argument('--output', required=True, help="保存预测结果的输出文件。")
    parser.add_argument('--test-set', required=True, help="包含待预测节点对的测试集文件。")
    args = parser.parse_args()

    # --- 算法参数 ---
    # ALPHA = 0.7
    ALPHA = 0.3
    MAX_PATH_LENGTH = 4

    # --- 主流程 ---
    start_time = time.time()
    graph = load_graph(args.input)
    target_pairs = load_target_pairs(args.test_set)
    
    predictions = []
    print("\n开始对测试集中的边进行预测 (Iteration)...")
    # for i, (u, v) in enumerate(target_pairs):
    #     weight = calculate_path_weight(graph, u, v, ALPHA, MAX_PATH_LENGTH)
    #     if weight > 0:
    #         predictions.append((u, v, weight))
    #     if (i + 1) % 10 == 0 or (i + 1) == len(target_pairs):
    #         print(f"  进度: {i + 1} / {len(target_pairs)} 对节点处理完成。")
    for i, (u, v) in enumerate(target_pairs):
        # 临时保存并移除 u<->v 的直接边（如果存在），以免直接边影响多跳路径计算
        orig_uv = None
        orig_vu = None
        if v in graph.get(u, {}):
            orig_uv = graph[u].pop(v)
        if u in graph.get(v, {}):
            orig_vu = graph[v].pop(u)

        try:
            weight = calculate_path_weight(graph, u, v, ALPHA, MAX_PATH_LENGTH)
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