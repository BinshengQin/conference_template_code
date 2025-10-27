# MST_minus.py (最终修正版，能正确保存到所有子目录)

import argparse
import os
import random
import numpy as np
from scipy.sparse import lil_matrix, csr_matrix

# ==============================================================================
# --- 函数定义部分 ---
# ==============================================================================

def adjacency_to_edges(adj_matrix):
    """将稀疏邻接矩阵(只存储非零边）转换为边列表"""
    edges = []
    adj_matrix = adj_matrix.tocoo()
    for i, j, w in zip(adj_matrix.row, adj_matrix.col, adj_matrix.data):
        if i < j and w != 0:
            edges.append((w, i, j))
    return edges

class UnionFind:
    def __init__(self, size):
        self.parent = list(range(size))
    def find(self, x):
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]
    def union(self, x, y):
        root_x = self.find(x)
        root_y = self.find(y)
        if root_x != root_y:
            self.parent[root_y] = root_x
            return True
        return False

def kruskal_mst(n, edges):
    """Kruskal算法生成随机生成树（不按权重排序，随机选边）"""
    edges_shuffled = edges.copy()
    random.shuffle(edges_shuffled)
    uf = UnionFind(n)
    mst_edges, discarded_edges = [], []
    processed_count = 0
    for edge in edges_shuffled:
        processed_count += 1
        w, u, v = edge
        if uf.find(u) != uf.find(v):
            uf.union(u, v)
            mst_edges.append((u, v, w))
        else:
            discarded_edges.append((u, v, w))
        if len(mst_edges) == n - 1:
            break
    if processed_count < len(edges_shuffled):
        remaining_edges_raw = edges_shuffled[processed_count:]
        reformatted_remaining = [(u, v, w) for w, u, v in remaining_edges_raw]
        discarded_edges.extend(reformatted_remaining)
    return mst_edges, discarded_edges

def generate_mst_from_adjacency(adj_matrix):
    n = adj_matrix.shape[0]
    edges = adjacency_to_edges(adj_matrix)
    mst_edges, discarded_edges = kruskal_mst(n, edges)
    return mst_edges, discarded_edges

def load_graph_from_file(filename, n):
    """从边列表文件加载无向图，构建稀疏邻接矩阵"""
    adj = lil_matrix((n, n), dtype=np.float32)
    with open(filename, "r") as f:
        for line in f:
            if not line or line.startswith('#'):
                continue
            parts = line.split(',')
            if len(parts) != 3: continue
            u, v, w = int(parts[0]), int(parts[1]), float(parts[2])
            if u >= n or v >= n: raise ValueError(f"节点索引超出范围: u={u}, v={v} (n={n})")
            if u == v: continue
            adj[u, v], adj[v, u] = w, w
    return adj.tocsr()

def create_node_mapping(file_path):
    """创建原节点到新序号（从0开始连续）的映射"""
    nodes = set()
    with open(file_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'): continue
            parts = line.split(',')
            if len(parts) < 3: continue
            u, v, _ = parts[:3]
            nodes.add(int(u)); nodes.add(int(v))
    sorted_nodes = sorted(nodes)
    return {node: idx for idx, node in enumerate(sorted_nodes)}

def remap_edgelist(input_path, output_path, node_map):
    """生成新边列表文件，节点ID从0开始连续"""
    with open(input_path, 'r') as f_in, open(output_path, 'w') as f_out:
        f_out.write("# Remapped Edge List (nodes start from 0)\n")
        for line in f_in:
            line = line.strip()
            if not line or line.startswith('#'): continue
            parts = line.split(',')
            if len(parts) < 3: continue
            u, v, weight = int(parts[0].strip()), int(parts[1].strip()), parts[2].strip()
            new_u, new_v = node_map.get(u), node_map.get(v)
            if new_u is not None and new_v is not None:
                f_out.write(f"{new_u},{new_v},{weight}\n")

def save_edges_to_file(edges_list, output_path, header="# u,v,weight\n"):
    """将一个边列表处理成 u<v 的标准格式，去重、排序后保存到文件。"""
    processed_edges, seen = [], set()
    for item in edges_list:
        if len(item) != 3: continue
        u, v, w = item
        if isinstance(w, str): w = float(w)
        if u > v: u, v = v, u
        if (u, v) not in seen:
            processed_edges.append((u, v, w))
            seen.add((u, v))
    edges_sorted = sorted(processed_edges, key=lambda x: (x[0], x[1]))
    with open(output_path, "w") as f_out:
        if header: f_out.write(header)
        for u, v, w in edges_sorted:
            f_out.write(f"{u},{v},{w}\n")

def sort_edgelist(input_path, output_path):
    """从文件读取边列表，然后使用通用函数处理并保存。"""
    edges = []
    with open(input_path, "r") as f_in:
        for line in f_in:
            line = line.strip()
            if not line or line.startswith("#"): continue
            parts = line.split(",")
            if len(parts) < 3: continue
            try:
                u, v, w = int(parts[0]), int(parts[1]), parts[2].strip()
                edges.append((u, v, w))
            except ValueError: continue
    save_edges_to_file(edges, output_path)

def generate_graph_with_removed_edges(mst_edges, discarded_edges, num_to_remove, graph_output_path, removed_output_path):
    """从原图中移除指定数量的非MST边，生成一个基准图，并保存被移除的边。"""
    if num_to_remove < 0: raise ValueError("要移除的边数不能为负数。")
    num_discarded_available = len(discarded_edges)
    if num_to_remove > num_discarded_available:
        print(f"警告：要移除的边数 ({num_to_remove}) > 可用数 ({num_discarded_available})。将移除所有非MST边。")
        num_to_remove = num_discarded_available
    
    shuffled_discarded = discarded_edges.copy()
    random.shuffle(shuffled_discarded)

    edges_that_were_removed = shuffled_discarded[:num_to_remove]
    edges_that_were_kept = shuffled_discarded[num_to_remove:]
    
    final_edges_for_graph = mst_edges + edges_that_were_kept
    
    save_edges_to_file(final_edges_for_graph, graph_output_path, header=f"# Training graph with {num_to_remove} edges removed.\n")
    save_edges_to_file(edges_that_were_removed, removed_output_path, header=f"# Test set: The {len(edges_that_were_removed)} edges that were removed.\n")

    print("-" * 20)
    print(f"成功生成训练图: {graph_output_path}")
    print(f"并保存了测试集: {removed_output_path}")
    print(f"新图总边数: {len(final_edges_for_graph)}")
    print("-" * 20)

# ==============================================================================
# --- 主程序部分 ---
# ==============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="数据预处理脚本，用于节点重映射、生成MST、以及创建挖边后的训练/测试集。",
        formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument('--input', required=True, help="原始数据集的路径, e.g., 'amazon_weight.txt'")
    parser.add_argument('--output-dir', required=True, help="所有预处理文件的输出目录, e.g., './preprocessed_data/amazon/'")
    parser.add_argument('--remove-list', type=int, nargs='+', default=[20, 50, 100, 200], 
                        help="一个或多个要挖掉的边的数量列表, e.g., --remove-list 20 50")
    args = parser.parse_args()

    # --- 自动化流程 ---

    # 步骤1：创建所有需要的子目录
    base_dir = args.output_dir
    base_files_dir = os.path.join(base_dir, "base_files")
    training_graphs_dir = os.path.join(base_dir, "training_graphs")
    test_sets_dir = os.path.join(base_dir, "test_sets")
    
    os.makedirs(base_files_dir, exist_ok=True)
    os.makedirs(training_graphs_dir, exist_ok=True)
    os.makedirs(test_sets_dir, exist_ok=True)

    # 步骤2：动态定义所有文件路径
    base_name = os.path.splitext(os.path.basename(args.input))[0]
    
    # 临时文件，可以放在主输出目录
    remapped_file = os.path.join(base_dir, f"{base_name}_remapped_temp.txt")
    
    # 基础文件路径
    sorted_file = os.path.join(base_files_dir, f"{base_name}_sorted.txt")
    mapping_file = os.path.join(base_files_dir, f"{base_name}_mapping.txt")
    mst_file = os.path.join(base_files_dir, f"{base_name}_mst.txt")
    discarded_file = os.path.join(base_files_dir, f"{base_name}_discarded.txt")

    # 步骤3：执行预处理
    print(f"--- 正在处理: {args.input} ---")
    print("\n步骤 3.1: 创建节点映射...")
    node_mapping = create_node_mapping(args.input)
    with open(mapping_file, "w") as f:
        f.write("original_id,new_id\n")
        for original_id, new_id in sorted(node_mapping.items()):
            f.write(f"{original_id},{new_id}\n")
    print(f"  -> 节点映射关系已保存到: {mapping_file}")

    print("\n步骤 3.2: 重映射并排序边列表...")
    remap_edgelist(args.input, remapped_file, node_mapping)
    sort_edgelist(remapped_file, sorted_file)
    os.remove(remapped_file) # 删除临时的重映射文件
    print(f"  -> 标准化的完整图已保存到: {sorted_file}")
    
    n = len(node_mapping)
    print(f"  -> 节点数量: {n}")
    
    print("\n步骤 3.3: 加载图并生成MST/非MST边...")
    adj = load_graph_from_file(sorted_file, n)
    mst_edges, discarded_edges = generate_mst_from_adjacency(adj)
    print(f"  -> MST边数: {len(mst_edges)}")
    print(f"  -> 非MST边（资源池）数量: {len(discarded_edges)}")

    # 步骤4：保存基础文件到 base_files/
    print("\n步骤 4: 保存基础文件...")
    save_edges_to_file(mst_edges, mst_file, header="# u,v,weight (MST edges)\n")
    print(f"  -> MST边已保存到: {mst_file}")
    
    save_edges_to_file(discarded_edges, discarded_file, header="# u,v,weight (Non-MST edges, the 'pool')\n")
    print(f"  -> 非MST边（资源池）已保存到: {discarded_file}")

    # 步骤5：批量生成训练图和测试集
    print(f"\n步骤 5: 正在为挖边数量 {args.remove_list} 生成训练图和测试集...")
    for num_to_remove in args.remove_list:
        # 为训练图和测试集构建完整的、带有子目录的路径
        graph_output_path = os.path.join(training_graphs_dir, f"graph_minus_{num_to_remove}_edges.txt")
        removed_output_path = os.path.join(test_sets_dir, f"graph_minus_{num_to_remove}_REMOVED.txt")
        
        generate_graph_with_removed_edges(
            mst_edges=mst_edges,
            discarded_edges=discarded_edges,
            num_to_remove=num_to_remove,
            graph_output_path=graph_output_path,
            removed_output_path=removed_output_path
        )

    print(f"\n✅ {args.input} 的所有预处理任务完成！")