import random
import argparse
import os

# --- 辅助函数 (可以从MST.py复制或导入) ---
def load_edgelist_as_set(filename):
    """以 u<v 的标准元组格式加载边列表到集合中，用于快速操作。"""
    edges = set()
    with open(filename, 'r') as f:
        # --- 这里是修改的部分 ---
        # 逐行读取，不再简单地跳过第一行
        for line in f:
            line = line.strip() # 去除首尾空白
            # 如果是空行，或者不是以数字开头（可以过滤掉表头和注释），则跳过
            if not line or not line[0].isdigit():
                continue
            
            parts = line.split(',')
            try: # 使用 try-except 块增加健壮性
                u, v, w = int(parts[0]), int(parts[1]), float(parts[2])
                if u > v: u, v = v, u  # 标准化
                edges.add((u, v, w))
            except (ValueError, IndexError):
                print(f"警告: 在文件 {filename} 中跳过格式错误的行: {line}")

    return edges

def save_edges_to_file(edges_set, output_path, header="# u,v,weight\n"):
    """将边集合排序后保存到文件。"""
    edges_sorted = sorted(list(edges_set), key=lambda x: (x[0], x[1]))
    with open(output_path, "w") as f_out:
        if header:
            f_out.write(header)
        for u, v, w in edges_sorted:
            f_out.write(f"{u},{v},{w}\n")
    print(f"成功保存 {len(edges_sorted)} 条边到: {output_path}")

def main():
    parser = argparse.ArgumentParser(
        description="基于一个基准图和其被移除的边集，生成新的派生图。",
        formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument('base_graph_file', type=str, help="基准图的边列表文件 (e.g., graph_minus_100_edges.txt)")
    
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--add', type=int, metavar='N', help="从移除池中随机选择N条边添加回图中。")
    group.add_argument('--remove', type=int, metavar='N', help="从图中的非MST边中再随机移除N条。")
    
    parser.add_argument('--mst-file', type=str, default='mst_matrix.txt', 
                        help="MST边列表文件 (仅在 --remove 模式下需要)。")
    parser.add_argument('--output', type=str, required=True, help="输出文件名。")
    
    args = parser.parse_args()

    # --- 推断并检查“已移除边”文件的路径 ---
    if '_edges.txt' not in args.base_graph_file:
        parser.error("基准图文件名应以 '_edges.txt' 结尾。")
    
    removed_pool_file = args.base_graph_file.replace('_edges.txt', '_REMOVED.txt')
    if not os.path.exists(removed_pool_file):
        parser.error(f"找不到对应的移除边池文件: {removed_pool_file}")

    # --- 加载数据 ---
    print(f"加载基准图: {args.base_graph_file}")
    base_edges = load_edgelist_as_set(args.base_graph_file)
    
    if args.add:
        # --- 添加边的逻辑 ---
        print(f"加载被移除的边池: {removed_pool_file}")
        removed_pool = list(load_edgelist_as_set(removed_pool_file)) # 转为列表以采样
        
        if args.add > len(removed_pool):
            print(f"警告: 想添加 {args.add} 条边，但池中只有 {len(removed_pool)} 条。将添加所有可用的边。")
            edges_to_add = removed_pool
        else:
            edges_to_add = random.sample(removed_pool, args.add)
            
        # 合并边集
        new_edges = base_edges.union(set(edges_to_add))
        
        # 保存
        header = f"#from {os.path.basename(args.base_graph_file)}, add {len(edges_to_add)}\n"
        save_edges_to_file(new_edges, args.output, header)

    elif args.remove:
        # --- 移除边的逻辑 ---
        if not os.path.exists(args.mst_file):
            parser.error(f"移除模式需要MST文件: {args.mst_file}")
            
        print(f"加载MST边: {args.mst_file}")
        mst_edges = load_edgelist_as_set(args.mst_file)
        
        # 找出基准图中所有可被移除的边（即非MST边）
        removable_candidates = list(base_edges - mst_edges)
        
        if args.remove > len(removable_candidates):
            print(f"警告: 想移除 {args.remove} 条边，但图中只有 {len(removable_candidates)} 条非MST边。将移除所有可移除的边。")
            edges_to_remove = set(removable_candidates)
        else:
            edges_to_remove = set(random.sample(removable_candidates, args.remove))
            
        # 从基准图中减去这些边
        new_edges = base_edges - edges_to_remove
        
        # 保存
        header = f"#from{os.path.basename(args.base_graph_file)}, move {len(edges_to_remove)}\n"
        save_edges_to_file(new_edges, args.output, header)

if __name__ == '__main__':
    main()
'''
终端调用用例：
    注意改:输入文件名,add参数,输出文件名
    python MST_derivative.py graph_minus_100_edges.txt --add 50 --output graph_minus_50_edges.txt
    python MST_derivative.py graph_minus_100_edges.txt --remove 100 --mst-file mst_matrix.txt --output graph_minus_200_edges.txt
'''