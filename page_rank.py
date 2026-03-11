#!/usr/bin/env python3
"""page_rank — PageRank algorithm with power iteration. Zero deps."""

def pagerank(graph, damping=0.85, iterations=100, tol=1e-8):
    nodes = set()
    for src, dsts in graph.items():
        nodes.add(src)
        nodes.update(dsts)
    nodes = sorted(nodes)
    n = len(nodes)
    idx = {node: i for i, node in enumerate(nodes)}
    rank = [1.0 / n] * n
    for _ in range(iterations):
        new_rank = [(1 - damping) / n] * n
        for src, dsts in graph.items():
            if not dsts: continue
            share = rank[idx[src]] / len(dsts)
            for dst in dsts:
                new_rank[idx[dst]] += damping * share
        # Handle dangling nodes
        dangling = sum(rank[idx[node]] for node in nodes if node not in graph or not graph[node])
        for i in range(n):
            new_rank[i] += damping * dangling / n
        diff = sum(abs(new_rank[i] - rank[i]) for i in range(n))
        rank = new_rank
        if diff < tol:
            break
    return {node: rank[idx[node]] for node in nodes}

def main():
    # Classic example
    web = {
        'A': ['B', 'C'],
        'B': ['C'],
        'C': ['A'],
        'D': ['C'],
    }
    ranks = pagerank(web)
    print("PageRank (damping=0.85):")
    for node, score in sorted(ranks.items(), key=lambda x: -x[1]):
        bar = "█" * int(score * 100)
        print(f"  {node}: {score:.4f} {bar}")
    print(f"  Sum: {sum(ranks.values()):.4f}")

    # Wikipedia example
    wiki = {
        '1': ['2', '3'],
        '2': ['3'],
        '3': ['1'],
        '4': ['2', '3'],
    }
    ranks2 = pagerank(wiki)
    print("\nWikipedia example:")
    for node, score in sorted(ranks2.items(), key=lambda x: -x[1]):
        print(f"  Page {node}: {score:.4f}")

if __name__ == "__main__":
    main()
