# max_weight_completer.py
import argparse
import sys
from collections import defaultdict, deque
import time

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
    nodes_in_pairs = set()
    with open(filename, 'r') as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith('#'):
                u, v, _ = map(float, line.split(','))
                u, v = int(u), int(v)
                pairs.append((u, v))
                nodes_in_pairs.add(u)
                nodes_in_pairs.add(v)
    print(f"加载了 {len(pairs)} 对目标节点进行预测，涉及 {len(nodes_in_pairs)} 个独立节点。")
    return pairs, nodes_in_pairs

def max_weight_path_from_start(graph, start_node):
    """基于BFS计算从单个起点到所有其他节点的最大权重积。"""
    dp = defaultdict(float)
    dp[start_node] = 1.0
    queue = deque([start_node])
    while queue:
        u = queue.popleft()
        for v, w in graph.get(u, {}).items():
            new_weight = dp[u] * w
            if new_weight > dp[v]:
                dp[v] = new_weight
                queue.append(v)
    return dp

# 从标准化的完整图计算
def compute_max_weight_multiplication(graph, start_node, pair_node):
    #除掉该pairnode的权重,表示没有边
    # graph[start_node][pair_node]=defaultdict[]
    
    # dp1= max_weight_path_from_start(graph, start_node)
    # dp2= max_weight_path_from_start(graph, pair_node)
    # return max(dp1[start_node], dp2[pair_node])
    # 上面为原代码，修改为下面的代码

    # 保存并移除原始边（如果存在）
    orig_uv = None
    orig_vu = None
    if pair_node in graph.get(start_node, {}):
        orig_uv = graph[start_node].pop(pair_node)
    if start_node in graph.get(pair_node, {}):
        orig_vu = graph[pair_node].pop(start_node)

    try:
        # 计算从 start_node 出发的最大权重积到所有节点
        dp_from_start = max_weight_path_from_start(graph, start_node)
        predicted = dp_from_start.get(pair_node, 0.0)
    finally:
        # 恢复原始边
        if orig_uv is not None:
            graph[start_node][pair_node] = orig_uv
        if orig_vu is not None:
            graph[pair_node][start_node] = orig_vu

    return float(predicted)


def main():
    parser = argparse.ArgumentParser(description="使用最大权重积模型预测指定边的权重。")
    #直接加载原图
    parser.add_argument('--input', required=True, help="输入的原图文件。")
    parser.add_argument('--output', required=True, help="保存预测结果的输出文件。")
    parser.add_argument('--test-set', required=True, help="包含待预测节点对的测试集文件。")
    args = parser.parse_args()

    # --- 主流程 ---
    start_time = time.time()
    # 加载标准化的完整图 ：{base_name}_sorted.txt"
    # print(args.input)
    graph = load_graph(args.input)
    
    target_pairs, nodes_to_run = load_target_pairs(args.test_set)

    predictions = []
    for  start_node, adjnode in target_pairs:
         predicted_weight = compute_max_weight_multiplication(graph, start_node, adjnode)
         predictions.append((start_node, adjnode, predicted_weight))


    # 归一化 (MWP的输出已经是[0,1]区间，无需额外归一化)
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