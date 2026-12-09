#!/usr/bin/python3
# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT


# DAG Scheduling Simulator
# Xiaotian Dai
# Real-Time Systems Group
# University of York, UK

# Note:
# This library is indepdent of other graph programming libraries, e.g., NetworkX.

import copy
def remove_nodes_in_list(nodes, nodes_to_remove):
    for i in nodes.copy():
        if i in nodes_to_remove:
            nodes.remove(i)

def find_concurrent_nodes(G, node):
    ''' find concurrent nodes
    '''
    ancs = find_ancestors(G, node, path=[])
    decs = find_descendants(G, node, path=[])

    V = list(G.keys())
    V.remove(node)
    remove_nodes_in_list(V, ancs)
    remove_nodes_in_list(V, decs)

    return V



def find_all_paths(G_, start_vertex, end_vertex, path=[]):
    """ find all paths from start_vertex to end_vertex in graph """
    graph = G_
    path = path + [start_vertex]
    
    if start_vertex == end_vertex:
        return [path]
    
    if start_vertex not in graph:
        return []
    
    paths = []
    for vertex in graph[start_vertex]:
        if vertex not in path:
            # solve this in a recursive way
            extended_paths = find_all_paths(G_,
                                            vertex, 
                                            end_vertex, 
                                            path)
            for p in extended_paths:
                paths.append(p)
    
    return paths



def find_longest_path_dfs(G_, start_vertex, end_vertex, weights):
    """ find the longest path with depth first search """

    # find all paths
    paths = find_all_paths(G_, start_vertex, end_vertex)
    
    # search for the critical path
    costs = []
    for path in paths:
        cost = 0
        for v in path:
            cost = cost + weights[v - 1]
        costs.append(cost)

    (m, i) = max((v,i) for i,v in enumerate(costs))

    return (m, paths[i])


def find_associative_nodes(G_, candidate_nodes, critical_path):
    """ find associative nodes that could block the critical path """
    associated_nodes = []

    # if there is any route from A -> B, then B is associated with A
    for S in candidate_nodes:
        for E in critical_path:
            if find_all_paths(G_, S, E):
                if S not in associated_nodes:  associated_nodes.append(S)

    return associated_nodes


def find_predecesor(G, node):
    precs = []
    for key in G:
        if node in G[key]:
            precs.append(key)

    return precs


def find_successor(G, node):
    if node in G:
        return G[node]
    else:
        return []


def find_ancestors(G, node, path=[]):
    G_copy = copy.deepcopy(G)
    return find_ancestors_iter(G_copy, node, path=[])


def find_ancestors_iter(G, node, path=[]):
    v_source = source(G)
    a = []

    #print(node)
    #print(path)

    if node == v_source:
        return []

    predecesor_nodes = find_predecesor(G, node)
    
    if not predecesor_nodes:
        return []

    remove_nodes(G, [node])

    for v in predecesor_nodes:
        path.append(v)
        find_ancestors_iter(G, v, path)

    #print(path)
    for i in path:
        if i not in a:
            a.append(i)
    
    a.sort()

    return a


def find_descendants(G, node, path=[]):
    G_copy = copy.deepcopy(G)
    return find_descendants_iter(G_copy, node, path=[])


def find_descendants_iter(G, node, path=[]):
    v_sink = sink(G)
    a = []
    
    #print(node)

    if node == v_sink:
        return []
    
    successor_nodes = find_successor(G, node)

    if not successor_nodes:
        return []

    remove_nodes(G, [node])

    for v in successor_nodes:
        path.append(v)
        find_descendants_iter(G, v, path)
    
    #print(path)
    for i in path:
        if i not in a:
            a.append(i)
    
    a.sort()

    return a


def remove_nodes(G, nodes):
    ''' remove nodes (and its related edges) from a graph
    '''
    for key, value in G.copy().items():
        if key in nodes:
            G.pop(key)
        else:
            for v in value:
                if v in nodes:
                    value.remove(v)


def sink(G):
    k = G.keys()
    return max(k) 


def source(G):
    return 1

def get_length_of_a_path(path,C_dict):
    length = 0
    for node in path:
        length += C_dict[node]
    return length



def get_distance(G,C_dict):
    distance = {}
    for node in G:
        paths = find_all_paths(G,1,node)
        max_length = 0
        for path in paths:
            length = get_length_of_a_path(path,C_dict)
            if (length > max_length):
                max_length = length
        distance[node] = max_length

    return distance

#get the parallelism of a node set
def get_parallelism(G,node_set,ance_dict):
    #assume nodes are  in topology order
    node_set.sort()
    parallelism =0
    checked_nodes = []
    for node in node_set:
        connected = False
        for checked_node in checked_nodes:
            assert(node not in ance_dict[checked_node])
            ance = ance_dict[node]
            if checked_node in ance:
                connected = True
                checked_nodes.remove(checked_node)
                break

        if (not connected) or (node == node_set[0]):
            parallelism += 1
        checked_nodes.append(node)
    assert(parallelism<= len(node_set))
    return parallelism

#test parallelism from Dai
def get_parallelism_dai(G, node):
    ''' test if delta(node) < n
    '''

    # start to iterative delta
    delta = 0
    node_left = node.copy()

    while node_left:
        # this search is limited to node,
        # so all keys and values that do not contain node_left will be removed
        G_new = copy.deepcopy(G)

        for key, value in G_new.copy().items():
            if key not in node_left:
                del G_new[key]
            else:
                value_new = value.copy()
                for j in value:
                    if j not in node_left:
                        value_new.remove(j)

                G_new[key] = value_new

        delta = delta + 1
        #if delta >= n:
            #print_debug("PARALLISM: False")
            #return False

        finished = False
        while not finished:
            for ve in node_left.copy():
                if find_predecesor(G_new, ve) == []:
                    node_left.remove(ve)
                    finished = True
                    break

        suc_ve = find_successor(G_new, ve)
        while suc_ve:
            suc_ve_first = suc_ve[0]
            if suc_ve_first in node_left:
                node_left.remove(suc_ve_first)
            suc_ve = find_successor(G_new, suc_ve_first)

    #print_debug("PARALLISM: True")
    return delta

if __name__ == "__main__":
    G = {1:[2,3,4], 2:[5,6], 3:[7,8], 4:[11], 5:[9], 6:[9], 7:[10], 8:[10], 9:[11], 10:[11], 11:[]}
    C = [1, 5, 6, 7, 3, 6, 4, 2, 9, 8, 1]

    #print(find_all_paths(G, 1, 11))
    #print(find_longest_path_dfs(G, 1, 11, C))
    
    #print(find_predecesor(G, 10))
    #print(find_successor(G, 6))

    print(find_descendants(G, 2))
    print(find_ancestors(G, 2))