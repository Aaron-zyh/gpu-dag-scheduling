# Copyright (c) 2026 Yuanhai Zhang and contributors
# SPDX-License-Identifier: MIT

from graph import find_all_paths,find_ancestors,find_concurrent_nodes
from get_DAG_tasks import get_reverse_dag
import math

class gpu_dag_analysis():
    def __init__(self, dag, C_dict,M,L,W):
        self.dag = dag
        self.node_num = len(dag.G)
        self.source = 1
        self.sink = self.node_num
        self.block_num = 0
        self.C_dict = C_dict.copy()

        #path level priority
        self.path_pri = {}
        #node level priority
        self.node_pri = {}
        #nodes in which path
        self.nodes_in_path = {}
        #core number
        self.M = M
        #length of longst path
        self.L = L
        #overall workload
        self.W = W

        #get reverse_dag
        self.reverse_dag = get_reverse_dag(self.dag)
        #the list of disjoint paths, priority: high->low(topology order)
        self.disjoint_paths=[]
        self.partitioned_nodes = set()
        #get down rank
        self.get_down_rank()

        
        #concurrent of each node
        self.get_concurrent()



    def get_concurrent(self):
        self.concurrent_node = {}
        for node in self.dag.G:
            self.concurrent_node[node] = find_concurrent_nodes(self.dag.G.copy(),node)
        pass

    def get_down_rank(self):
        # get ancestors
        self.ance = {}
        for node in self.dag.G:
            self.ance[node] = find_ancestors(self.dag.G.copy(),node)
            #print(node,self.ance[node])
        # get low rank
        self.down_rank = {}
        for node in self.dag.G:
            down_rank = self.C_dict[node]
            for ance in self.ance[node]:
                down_rank += self.C_dict[ance]
            self.down_rank[node] = down_rank
            #print (down_rank)

    # partition the DAG into a seris of disjoint paths
    def path_partition(self,cur_node,_cur_path):
        cur_path = _cur_path.copy()
        # add cur_node in current path
        cur_path.insert(0, cur_node)
        prev = self.reverse_dag[cur_node]
        #sorted as down_rank value, reversed
        prev.sort(key = lambda x:self.down_rank[x],reverse=True)
        # recursion next
        for node in prev:
            self.path_partition(node,cur_path)
        #The path is over here
        #remove partitioned node & add partitioned
        for node in cur_path.copy():
            if node in self.partitioned_nodes:
                cur_path.remove(node)
            else:
                self.partitioned_nodes.add(node)
        if cur_path:
            self.disjoint_paths.append(cur_path)
        
        #form path of node: key-> value == node->path_idx 
        for node in cur_path:
            self.nodes_in_path[node] = len(self.disjoint_paths)
        return
    #path_pri = parition order
    def set_pri(self):
        max_path_pri = len(self.disjoint_paths)
        cur_path_pri = max_path_pri
        max_node_pri = self.node_num
        cur_node_pri = max_node_pri
        for i in range(max_path_pri):
            #path_pri
            self.path_pri[i] = cur_path_pri
            cur_path_pri -= 1
            # node_pri = path_pri
            path = self.disjoint_paths[i]
            for node in path:
                self.node_pri[node] = cur_node_pri
                cur_node_pri -= 1
            

            
    
    #get critical_nodes and their order
    def confirm_critical_nodes_order(self):
        #find_critical_nodes
        self.ciritical_nodes = set()
        for node in self.dag.G:
            preds =self.reverse_dag[node]
            if len(preds) >1:
                self.ciritical_nodes.add(node)

        #  sort critical nodes with corresponding path priority.
        self.sorted_critical_nodes= []
        for path in self.disjoint_paths:
            for node in path:
                if node in self.ciritical_nodes:
                    #insert into sorted critical paths
                    insert = False
                    for idx, critics in enumerate(self.sorted_critical_nodes):
                        if node in self.ance[critics]:
                            insert = True
                            break
                    if not insert:
                        self.sorted_critical_nodes.append(node)
                    else:
                        self.sorted_critical_nodes.insert(idx,node)

        
#        print(self.sorted_critical_nodes)
#        for node in self.sorted_critical_nodes:
#            print(self.node_pri[node],end= ' ')
#        print('')
        for idx, critics in enumerate(self.sorted_critical_nodes[:-1]):
            a = critics
            for b in self.sorted_critical_nodes[idx:]:
                assert(b not in self.ance[a])
            



    #get blocks & path & balance pair 
    def get_blocks(self):
        #print(self.sorted_critical_nodes)
        #form predecessor block of each critical
        self.blocks = []
        for critical in self.sorted_critical_nodes:
            cur_block = []
            for node in self.ance[critical]:
                insert = True
                for block in self.blocks:
                    if node in block:
                        insert = False
                        break
                if insert:
                    cur_block.append(node)
            self.blocks.append(cur_block)
        #tail
        # A chain has no join: all nodes belong to the serial tail.
        last_critical = self.sorted_critical_nodes[-1] if self.sorted_critical_nodes else 1
        self.tail = set()
        for node in range(last_critical,self.node_num+1):
            self.tail.add(node)
#        for block in self.blocks:
#            print(block)
        self.block_path_sets = []
        for critic_idx,critical in enumerate(self.sorted_critical_nodes):
            cur_block = self.blocks[critic_idx]
            critical_preds = self.reverse_dag[critical]
            critical_preds.sort(key = lambda x:self.down_rank[x],reverse=True)
            cur_path_set = []
            #form path in each block
            for pred in critical_preds:
                path = []
                node = pred
                while(node in cur_block):
                    path.insert(0,node)
                    #reach source, no predecessor
                    if node == 1:
                        break
                    node = self.reverse_dag[node][0]
                cur_path_set.append(path)
            self.block_path_sets.append(cur_path_set)
        return
    
            

    # balance group form & scale parallelism & time analysis
    def scale_parallelism(self):
        #the released nodes, only source node at beginning
        self.released_node = set()
        self.released_node.add(1)
        #the finished nodes
        self.finished_node = set()
        #relave response time of each block
        self.R_block = []
        #parallelism of each node (to be set)
        self.parallelism = {}
        # residual workload of each node,update each balance group
        self.residual_C = self.C_dict.copy()
        #additional dependency, pred: (succ,seg_idx)
        self.addition_depend = {}
        #node segmentation, node:[seg1_C,seg2_C...], appear each balance group
        self.node_segmentation = {}
        #node parallelism
        self.parallelism = {}
        for node in range(1,self.node_num+1):
            self.parallelism[node] = -1
        #partitioned_node (node been segmented)
        self.partitioned_parallelism = {}
        #node_partition_time
        self.node_segmentation_times = 0
        self.balance_groups = []
        for block_idx, cur_critic in enumerate(self.sorted_critical_nodes):
            cur_R_block = 0
            cur_block = self.blocks[block_idx]
            cur_path_set = self.block_path_sets[block_idx]
            block_balance_groups = []
            path_num = len(cur_path_set)
            len_of_paths = [len(path) for path in cur_path_set]
            idx_for_balance = [0 for _ in range(path_num)]
            # start form balance group
            while(sum(idx_for_balance) < sum (len_of_paths)):
                #start forming balance group
                balance_group_R = 0
                #form balance group
                cur_balance_group = []
                #node in which path is a dictionary node:belong_path_idx
                node_in_which_path = {}
                for path_idx, path in enumerate(cur_path_set):
                    # try to get the head node that not finshed into balance group
                    node_idx = idx_for_balance[path_idx]
                    while (node_idx < len(path)):
                        node = path[node_idx]
                        if node in self.finished_node:
                            # ignore finished node
                            node_idx += 1
                            idx_for_balance[path_idx] = node_idx
                        else:
                            break
                    if node_idx < len(path):
                        cur_node = path[node_idx]
                        cur_balance_group.append(cur_node)
                        if cur_node not in node_in_which_path:
                            node_in_which_path[cur_node] = [path_idx]
                        else:
                            node_in_which_path[cur_node].append(path_idx)

                # remove redundant
                cur_balance_group_set = set(cur_balance_group)
                #identical balance group
                balance_group_unique = list(cur_balance_group_set)
                balance_group_unique.sort(key = lambda x:self.down_rank[x],reverse=True)
                #no node to process continue
                if not balance_group_unique:
                    continue
                # at most M node
                if len(balance_group_unique) > self.M:
                    balance_group_unique = balance_group_unique[:self.M]

                c_of_each_node = [self.residual_C[n] for n in balance_group_unique]
                # if max workload > M , only keep max node
                if (max(c_of_each_node)) > self.M:
                    pass
                    max_node_index = c_of_each_node.index(max(c_of_each_node))
                    max_node = balance_group_unique[max_node_index]
                    balance_group_unique = [max_node]
                #workload of actual balance group
                c_balance = [self.residual_C[n] for n in balance_group_unique]
                W_balance = sum(c_balance)
                #get parallel node
                concurennt_balance = set()
                for node in balance_group_unique:
                    for con_node in self.concurrent_node[node]:
                        if (con_node in self.released_node) and not (con_node in self.finished_node) and not (con_node in balance_group_unique):
                            concurennt_balance.add(con_node)
                para_balance_group = list(concurennt_balance)
                para_balance_group.sort(key = lambda x:self.down_rank[x],reverse=True)


                #parallelism of each node in balance group
                m = [ 0 for _ in range(len(balance_group_unique))] 
                for node_idx, node in enumerate(balance_group_unique):
                    # ideal parallelism with round_up
                    m[node_idx] = min(math.ceil(self.residual_C[node]) ,round(c_balance[node_idx]/W_balance * self.M))
                #if launch a parallel node
                launch_para = False
                #adjust the parallelism and get response time
                if sum(m)== self.M:
                    # just fit, do not adjust m of each node 
                    pass
                elif sum(m) > self.M:
                    #minimize m until fit in
                    node_idx = -1
                    while(sum(m) > self.M):
                        m[node_idx] = max(0,m[node_idx]-1)
                        node_idx -= 1
                        if node_idx < -len(m):
                            node_idx = -1
                elif sum(m) < self.M:
                    #launch parallel nodes
                    launch_para = True
                    pass
                else:
                    pass
                #get R of node, balance_group
                R_node = [ 0 for _ in range(len(balance_group_unique))] 
                for node_idx,node_m in enumerate(m):
                    if node_m >0:
                        node = balance_group_unique[node_idx]
                        R_node[node_idx] = self.residual_C[node] /node_m
                        #update the actual parallelism
                        if node not in self.node_segmentation:
                            self.parallelism[node] = node_m
                        else:
                            cur_node_seg = len(self.node_segmentation)
                            self.partitioned_parallelism[(node,cur_node_seg)] = node_m
                        #update finished_node
                        self.finished_node.add(node)
                        #update realese node
                        for succ_node in self.dag.G[node]:
                            if self.if_relesed(succ_node):
                                self.released_node.add(succ_node)
                        # upate next idx
                        path_idx_l = node_in_which_path[node]
                        for path_idx in path_idx_l:
                            idx_for_balance[path_idx] += 1
                    else:
                        #The node is too small to get a SM, just try to fit in next balance group
                        R_node[node_idx] = 0
                balance_group_R = max(R_node)
                # get the max_R_node
                max_R_node_idx = R_node.index(max(R_node))
                max_R_node = balance_group_unique[max_R_node_idx]
                block_balance_groups.append({
                    "nodes": balance_group_unique.copy(),
                    "parallel_nodes": para_balance_group.copy(),
                })
                #R gap of each node 
                R_gap = [0 for _ in range(len(m))]
                for node_idx,node_m in enumerate(m):
                    R_gap[node_idx] = balance_group_R - R_node[node_idx] 
                #print(R_gap)                
                #launch parallel node
                if launch_para:
                    remain_SM = self.M - sum(m)
                    assert(remain_SM >=1)
                    remain_time = balance_group_R
                    remain_W = remain_SM * remain_time
                    if para_balance_group:
                        #print("remain_SM,remain_time,remain_W:", remain_SM,remain_time,remain_W)
                        para_c_list= [self.residual_C[n] for n in para_balance_group]
                        #print(para_c_list)
                        #print("*"*10)
                    #para_balance_group is already sorted
                    for node in para_balance_group:
                        if remain_W <=0 :
                            break
                        cur_seg_inedex = 0
                        node_workload = self.residual_C[node]
                        # choose a parallel node to fit in
                        if node_workload <= remain_W:
                            para_m = min(remain_SM, node_workload)
                            if node not in self.node_segmentation:
                                self.parallelism[node] = para_m
                            else:
                                # set parallelism for partitioned node
                                self.partitioned_parallelism[node].append(para_m)
                                cur_seg_inedex = len(self.partitioned_parallelism[node])
                            remain_W -= node_workload
                            #Update this node
                            self.finished_node.add(node)
                            #released node
                            for succ_node in self.dag.G[node]:
                                if self.if_relesed(node):
                                    self.released_node.add(succ_node)
                            # add dependency from this node tothe succ of max_R
                            for succ_node in self.dag.G[max_R_node]:
                                if node in self.addition_depend:
                                    self.addition_depend[(node,cur_seg_inedex)].append(succ_node)
                                else:
                                    self.addition_depend[(node,cur_seg_inedex)] = [succ_node]
                        else:
                            self.node_segmentation_times += 1
                            #node_workload > remain_W
                            # node segmentation
                            para_m = min(remain_SM, node_workload)
                            cur_seg_inedex = -1
                            if node not in self.node_segmentation:
                                cur_seg_inedex = 0
                                self.node_segmentation[node] = [remain_W,node_workload - remain_W]
                                self.partitioned_parallelism[node] = [para_m]
                            else:
                                cur_seg_inedex = len(self.node_segmentation)
                                #this node already been partitioned
                                node_remain_w = node_workload - remain_W
                                self.node_segmentation[node][-1] = remain_W
                                self.node_segmentation[node].append(node_remain_w)
                                self.partitioned_parallelism[node].append(para_m)
                            self.residual_C[node] = self.residual_C[node] - remain_W
                            remain_W = 0
                            # add dependency from this node segment tothe succ of max_R
                            for succ_node in self.dag.G[max_R_node]:
                                if (node,cur_seg_inedex) in self.addition_depend:
                                    self.addition_depend[(node,cur_seg_inedex)].append(succ_node)
                                else:
                                    self.addition_depend[(node,cur_seg_inedex)] = [succ_node]
                            pass
                #To keep topology other non-executed para node 
                max_R_node_seg = 0
                if max_R_node in self.node_segmentation:
                    max_R_node_seg = len(self.node_segmentation[max_R_node]) -1 
                for para_node in para_balance_group:
                    if para_node not in self.finished_node:
                        para_node_seg = 0
                        if para_node in self.node_segmentation:
                            para_node_seg = len(self.node_segmentation[para_node]) -1
                        # should start after max_R_node
                        if max_R_node in self.addition_depend:
                            self.addition_depend[(max_R_node,max_R_node_seg)].append((para_node,0))
                        else:
                            self.addition_depend[(max_R_node,max_R_node_seg)] = [(para_node,0)]
                cur_R_block += balance_group_R
                #print("balance_group_R: ", balance_group_R)
            #end while
            self.R_block.append(cur_R_block)
            self.balance_groups.append(block_balance_groups)
            #balance-group-level done
            #update the system
            #1.update the released node (Done)
            #2. update the residual workload (not inolve node seperation)
            #3. add dependency (done)
            #4. update finished_node and index of each path (Done)
        #end block for
        #for tail
        self.R_tail = 0
        for node in self.tail:
            self.parallelism[node] = min(self.residual_C[node],self.M)
            cur_R_node = self.residual_C[node] / self.parallelism[node]
            self.R_tail += cur_R_node

        overall_R = sum(self.R_block) + self.R_tail
        #print(overall_R)
        #save the makespan (self.overall_R), parallelism (self.parallelism), self.addition_depend
        self.overall_R = round(overall_R)
        #print("overall_R: ",overall_R)
        return

    def if_relesed(self,node):
        released = True
        for pred in self.reverse_dag[node]:
            if pred not in self.finished_node:
                released = False
                break
        return released
    
    #baseline aware
    def get_baseline_R(self):
        base_line_R = 0
        self.baseline_node_R = {}
        self.baseline_node_m = {}
        for node in self.dag.G:
            w = self.C_dict[node]
            node_m = min (self.M,w)
            node_R = w /node_m
            self.baseline_node_R[node] = node_R
            self.baseline_node_m[node] = node_m
            base_line_R += node_R
        #print("base_line_R: ",base_line_R)
        self.baseline_R = round(base_line_R)

    #baseline unaware(do not know M)(Graham_para)
    def get_base_u_R(self):
        base_u_R = 0
        self.base_u_node_R = {}
        self.base_u_node_m = {}
        for node in self.dag.G:
            w = self.C_dict[node]
            node_m = w
            node_R = math.ceil(w/self.M)
            self.base_u_node_R[node] = node_R
            self.base_u_node_m[node] = node_m
            base_u_R += node_R
        #print("base_u_R: ",base_u_R)
        self.base_u_R = round(base_u_R)

    #assume each node get maximum parallelism
    def get_graham_R(self):
        #graham_seq
        R_graham_seq = self.L + ((self.W -self.L)/self.M)
        #graham_para (L is the path with max node number)
        paths = find_all_paths(self.dag.G.copy(), self.source, self.sink)
        node_num_of_paths = [len(p) for p in paths]
        max_node_m = max(node_num_of_paths)
        R_graham_para = max_node_m + ((self.W - max_node_m)/ self.M)
        #print("R_graham_seq: ",R_graham_seq)
        #print("R_graham_para: ",R_graham_para)
        self.graham_seq_R = round(R_graham_seq)
        self.graham_para_R = round(R_graham_para)

    def write_to_json(self, filename="schedule.json"):
        from datetime import datetime
        import json

        print("\n=== Preparing JSON Export ===")
        print("Original DAG edges:", sum(len(v) for v in self.dag.G.values()))
        print("Scheduled dependencies:", len(getattr(self, "addition_depend", {})))

        data = {
            "meta": {
                "total_time": getattr(self, "overall_R", None),
                "baseline_time": getattr(self, "baseline_R", None),
                "graham_bound": getattr(self, "graham_para_R", None),
                "num_nodes": len(self.dag.G),
                "num_segments": sum(len(v) for v in getattr(self, "node_segmentation", {}).values()),
                "generated_at": datetime.now().isoformat()
            },
            "nodes": [],
        }

        # === 节点信息 ===
        print("\n[1] Processing nodes...")
        for node in self.dag.G:
            node_info = {
                "id": node,
                "workload": self.C_dict.get(node, None),
                "parallelism": self.parallelism.get(node, None),
                "segments": []
            }

            # 分段信息
            segs = getattr(self, "node_segmentation", {}).get(node, [])
            seg_paras = getattr(self, "partitioned_parallelism", {}).get(node, [self.parallelism.get(node, 1)])

            for i, seg_work in enumerate(segs):
                seg_id = f"{node}_{i}"
                seg_para = seg_paras[i] if i < len(seg_paras) else seg_paras[-1]
                node_info["segments"].append({
                    "id": seg_id,
                    "work": seg_work,
                    "parallel": seg_para
                })

            data["nodes"].append(node_info)

        # === 原始依赖关系（schedule前）===
        print("\n[2] Processing original dependencies...")
        original_deps = {}
        for src, dsts in self.dag.G.items():
            # 确保 JSON 可序列化
            if isinstance(dsts, set):
                dsts = list(dsts)
            original_deps[str(src)] = dsts
        data["original_dependencies"] = original_deps

        # === 调度后的依赖关系（schedule后）- 清理版本 ===
        print("\n[3] Processing and cleaning scheduled dependencies...")
        add_deps = getattr(self, "addition_depend", {})

        # 统计信息
        stats = {
            'total': 0,
            'removed_node0': 0,
            'removed_self_loop': 0,
            'removed_invalid': 0,
            'kept': 0
        }

        cleaned_deps = {}

        if isinstance(add_deps, dict):
            for key, successors in add_deps.items():
                # 解析key: (node_id, seg_idx)
                if isinstance(key, tuple) and len(key) == 2:
                    node_id, seg_idx = key
                else:
                    print(f"  Warning: Unusual key format: {key}")
                    stats['removed_invalid'] += 1
                    continue

                # 清理successors
                valid_successors = []

                for succ in successors:
                    stats['total'] += 1

                    # 提取successor的节点ID
                    if isinstance(succ, tuple):
                        succ_id = succ[0]
                    elif isinstance(succ, int):
                        succ_id = succ
                    else:
                        print(f"  Warning: Unusual successor format: {succ}")
                        stats['removed_invalid'] += 1
                        continue

                    # 检查1: 跳过节点0
                    if succ_id == 0:
                        print(f"  Removed: ({node_id}, {seg_idx}) -> {succ} (node 0 reference)")
                        stats['removed_node0'] += 1
                        continue

                    # 检查2: 跳过自循环
                    if succ_id == node_id:
                        print(f"  Removed: ({node_id}, {seg_idx}) -> {succ} (self-loop)")
                        stats['removed_self_loop'] += 1
                        continue

                    # 检查3: 验证节点存在
                    if succ_id not in self.dag.G:
                        print(f"  Warning: ({node_id}, {seg_idx}) -> {succ_id} (target node not in DAG)")
                        stats['removed_invalid'] += 1
                        continue

                    # 有效的依赖
                    valid_successors.append(succ)
                    stats['kept'] += 1

                # 只保留有有效successors的entry
                if valid_successors:
                    key_str = f"({node_id}, {seg_idx})"
                    cleaned_deps[key_str] = valid_successors
                else:
                    print(f"  Removed entry: ({node_id}, {seg_idx}) (no valid successors)")

            data["scheduled_dependencies"] = cleaned_deps
        elif isinstance(add_deps, list):
            # 如果是列表格式，也进行清理
            cleaned_list = []
            for dep in add_deps:
                if isinstance(dep, tuple):
                    cleaned_list.append(list(dep))
                else:
                    cleaned_list.append(dep)
            data["scheduled_dependencies"] = cleaned_list
        else:
            data["scheduled_dependencies"] = add_deps

        # === 打印清理统计 ===
        print("\n=== Cleaning Statistics ===")
        print(f"Total dependencies processed: {stats['total']}")
        print(f"Kept (valid):                 {stats['kept']}")
        print(f"Removed:")
        print(f"  - Node 0 references:        {stats['removed_node0']}")
        print(f"  - Self-loops:               {stats['removed_self_loop']}")
        print(f"  - Invalid format/nodes:     {stats['removed_invalid']}")
        print(
            f"Total removed:                {stats['removed_node0'] + stats['removed_self_loop'] + stats['removed_invalid']}")

        # === 写入 JSON 文件 ===
        print(f"\n[4] Writing to {filename}...")
        with open(filename, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

        print(f"✅ Scheduling scheme exported to {filename}")
        print(f"   - Nodes: {len(data['nodes'])}")
        print(f"   - Original dependencies: {len(data['original_dependencies'])}")
        print(f"   - Scheduled dependencies: {len(data['scheduled_dependencies'])}")
        print(f"   - Segments: {data['meta']['num_segments']}")


    def run(self):
        # path parition
        self.path_partition(self.sink,[])
        self.set_pri()
        #get critical_nodes and their order
        self.confirm_critical_nodes_order()
        #get blocks
        self.get_blocks()
        #get the proposed makespan
        self.scale_parallelism()
        #method of other result
        self.get_baseline_R()
        self.get_base_u_R()
        self.get_graham_R()
        self.write_to_json()
        return self.overall_R, self.baseline_R,self.base_u_R, self.graham_para_R
