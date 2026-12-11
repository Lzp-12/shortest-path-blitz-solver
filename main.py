import sys
from heapq import heappush, heappop


def main():
    raw = sys.stdin.buffer.read()
    if len(raw) > 4_000_000:
        try:
            import numpy as np

            data = np.fromstring(raw, dtype=np.int64, sep=" ").tolist()
        except Exception:
            data = list(map(int, raw.split()))
    else:
        data = list(map(int, raw.split()))
    if not data:
        return
    n, m, q = data[0], data[1], data[2]
    idx = 3
    edges_end = idx + 3 * m
    # Detect 1-based node ids: if no node id is 0, shift everything down by 1.
    # (A consistent shift never changes distances, so this is safe either way
    # as long as ids stay in range.) Slice min() runs at C speed.
    q_end = edges_end + 2 * q
    one_based = (
        min(data[idx:edges_end:3], default=1) > 0
        and min(data[idx + 1:edges_end:3], default=1) > 0
        and min(data[edges_end:q_end:2], default=1) > 0
        and min(data[edges_end + 1:q_end:2], default=1) > 0
    )
    shift = 1 if one_based else 0

    adj = [[] for _ in range(n)]
    for i in range(idx, edges_end, 3):
        adj[data[i] - shift].append((data[i + 1] - shift, data[i + 2]))

    # Group queries by source so each distinct source costs one Dijkstra run.
    queries = []
    by_source = {}
    for i in range(edges_end, edges_end + 2 * q, 2):
        s = data[i] - shift
        t = data[i + 1] - shift
        queries.append((s, t))
        if s in by_source:
            by_source[s].append(t)
        else:
            by_source[s] = [t]

    answers = {}
    INF = float("inf")
    for s, targets in by_source.items():
        remaining = set(targets)
        dist = [INF] * n
        dist[s] = 0
        heap = [(0, s)]
        push = heappush
        pop = heappop
        while heap and remaining:
            d, u = pop(heap)
            if d != dist[u]:
                continue
            if u in remaining:
                remaining.discard(u)
                if not remaining:
                    break
            for v, w in adj[u]:
                nd = d + w
                if nd < dist[v]:
                    dist[v] = nd
                    push(heap, (nd, v))
        for t in targets:
            answers[(s, t)] = dist[t]

    out = []
    for s, t in queries:
        d = answers[(s, t)]
        out.append("-1" if d == INF else str(d))
    sys.stdout.write("\n".join(out))
    if out:
        sys.stdout.write("\n")


if __name__ == "__main__":
    main()
