# Copyright (c) 2026 Yuanhai Zhang and contributors
# SPDX-License-Identifier: MIT

import random
import copy
import networkx as nx

from task import DAGTask

from graph import find_longest_path_dfs, find_predecesor, find_successor, find_ancestors, find_descendants


def get_reverse_dag(dag):
    reverse_dag = {}
    for i in dag.V:
        reverse_dag[i] = []
    for i in dag.V:
        for j in dag.G[i]:
                reverse_dag[j].append(i)
    return reverse_dag

def get_DAG_tasks(task_idx,task_prefix,L_ratio=-1,desired_avg_C=20):
    
    random.seed(0)

    # load the DAG task
    dag_task_file = "./"+task_prefix+"Tau_{:d}.gpickle".format(task_idx)

    G = nx.read_gpickle(dag_task_file)

    # formulate the graph list
    G_dict = {}
    C_dict = {}
    V_array = []
    max_key = 0
    for u, v, weight in G.edges(data='label'):
        if u not in G_dict:
            G_dict[u] = [v]
        else:
            G_dict[u].append(v)

        if v > max_key:
            max_key = v

        if u not in V_array:
            V_array.append(u)
        if v not in V_array:
            V_array.append(v)

        C_dict[u] = weight
    
    C_dict[max_key] = 1
    
    G_dict[max_key] = []

    #Period
    T = G.graph['T'] 
    

    # formulate the c list (c[0] is c for v1!!)
    C_array = []
    for key in sorted(C_dict):
        C_array.append(C_dict[key])

    # scale the C of each node
    node_num = len(C_array)
    avg_C = sum(C_array)/node_num
    #print("old max_c,avg_c ", max(C_array),avg_C)
    #the desired average kernel
    if desired_avg_C <= 0:
        raise ValueError("desired_avg_C must be positive")
    scale_ratio = desired_avg_C/avg_C
    for node in C_dict:
        old_C = C_dict[node]
        new_C = int(round(max(1, old_C*scale_ratio)))
        #change C_dict and C_array
        C_dict[node] = new_C
        C_array[node-1] = new_C
        pass


    #find longest path
    V_array.sort()
    L, lamda = find_longest_path_dfs(G_dict, V_array[0], V_array[-1], C_array)
    W = sum(C_array)

    VN_array = V_array.copy()

    for i in lamda:
        if i in VN_array:
            VN_array.remove(i)


# scale L (the length of the critical path)
    if L_ratio != -1:
        # print("Old L ratio:", L * 1.0 / W)

        L_old = L
        vol_old = W - L

        L_new = L_ratio * W
        vol_new = (1 - L_ratio) * W

        L_multiplier = L_new / L_old

        L = 0
        for i in lamda:
            C_dict[i] = max(round(C_dict[i] * L_multiplier), 1)
            L = L + C_dict[i]

        vol_multiplier = vol_new / vol_old
        for i in VN_array:
            C_dict[i] = max(round(C_dict[i] * vol_multiplier), 1)

        # formulate the c list (c[0] is c for v1!!)
        C_array = []
        for key in sorted(C_dict):
            C_array.append(C_dict[key])

        # check critical path!!!!
        L_prime, lamda_prime = find_longest_path_dfs(G_dict, V_array[0], V_array[-1], C_array)

        if lamda_prime != lamda or L_prime != L:
            raise Exception("Lambda does not hold!")

    return G_dict, C_dict, C_array, lamda, VN_array, L, W

if __name__ == "__main__":
    dag = get_DAG_tasks(0,"data/data-generic/")
    #dag = get_DAG_tasks(0,"uniform")