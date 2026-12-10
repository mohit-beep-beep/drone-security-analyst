"""Optimal assignment (Hungarian / Kuhn-Munkres, O(n^3)) without scipy."""


def hungarian(cost):
    """Minimum-cost assignment for a rectangular cost matrix (list of lists).
    Returns list of (row, col) pairs, one per row if rows <= cols (else one per col)."""
    if not cost or not cost[0]:
        return []
    transpose = len(cost) > len(cost[0])
    if transpose:
        cost = [list(r) for r in zip(*cost)]
    n, m = len(cost), len(cost[0])
    INF = float("inf")
    u, v, p, way = [0.0] * (n + 1), [0.0] * (m + 1), [0] * (m + 1), [0] * (m + 1)
    for i in range(1, n + 1):
        p[0], j0 = i, 0
        minv, used = [INF] * (m + 1), [False] * (m + 1)
        while True:
            used[j0] = True
            i0, delta, j1 = p[j0], INF, 0
            for j in range(1, m + 1):
                if not used[j]:
                    cur = cost[i0 - 1][j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j], way[j] = cur, j0
                    if minv[j] < delta:
                        delta, j1 = minv[j], j
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    pairs = [(p[j] - 1, j - 1) for j in range(1, m + 1) if p[j]]
    return sorted((c, r) for r, c in pairs) if transpose else sorted(pairs)


def max_weight(weight):
    """Maximum-weight assignment; pairs with weight 0 are dropped."""
    if not weight or not weight[0]:
        return []
    hi = max(max(r) for r in weight)
    return [(r, c) for r, c in hungarian([[hi - w for w in row] for row in weight]) if weight[r][c] > 0]
