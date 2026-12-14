# Minimum vertex cover size = N - (maximum independent set size).
# Exact bitmask search for the MIS: isolated/leaf kernel reductions and
# component splitting first, otherwise branch on a max-degree vertex
# (take it, or drop it) with memoisation on the remaining mask. A greedy /
# clique-cover bound pair was measured and removed: on sparse regular
# graphs it cost more per node than the branching it saved.
import os
import sys
from functools import lru_cache

sys.setrecursionlimit(10000)


def solve_graph(n, adj):
    closed = [adj[v] | (1 << v) for v in range(n)]

    @lru_cache(maxsize=None)
    def mis(mask):
        cnt = 0
        # Kernel reductions, one at a time so a removal never invalidates
        # the next: an isolated vertex is always taken; for a leaf, some
        # maximum set contains the leaf and not its only neighbour.
        while mask:
            m = mask
            acted = False
            while m:
                lsb = m & -m
                v = lsb.bit_length() - 1
                nb = adj[v] & mask
                if not nb:
                    cnt += 1
                    mask ^= lsb
                    acted = True
                    break
                if not nb & (nb - 1):
                    cnt += 1
                    mask &= ~lsb & ~nb
                    acted = True
                    break
                m ^= lsb
            if not acted:
                break
        if not mask:
            return cnt
        # Branch on a maximum-degree vertex: take it (its neighbours are
        # out) or drop it. Component splitting inside the recursion and a
        # greedy/clique-cover bound pair were both measured slower on the
        # practice batch than this plain branch, so they stay out.
        best_v, best_d = -1, -1
        m = mask
        while m:
            lsb = m & -m
            v = lsb.bit_length() - 1
            d = (adj[v] & mask).bit_count()
            if d > best_d:
                best_d, best_v = d, v
            m ^= lsb
        take = 1 + mis(mask & ~closed[best_v])
        drop = mis(mask & ~(1 << best_v))
        return cnt + (take if take >= drop else drop)

    # Split the whole graph into components once, up front: forests and
    # disjoint unions then cost the sum of their parts, not the product.
    rest = (1 << n) - 1
    total_mis = 0
    while rest:
        seed = (rest & -rest).bit_length() - 1
        seen = 1 << seed
        frontier = seen
        while frontier:
            nxt = 0
            f = frontier
            while f:
                lsb = f & -f
                nxt |= adj[lsb.bit_length() - 1]
                f ^= lsb
            frontier = nxt & rest & ~seen
            seen |= frontier
        total_mis += mis(seen)
        rest &= ~seen
    return n - total_mis


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    names = [x for x in os.listdir(in_dir) if x.endswith(".in")]
    names.sort()
    name = names[0]
    with open(os.path.join(in_dir, name), "rb") as fh:
        nums = list(map(int, fh.read().split()))
    pos = 0
    t = nums[pos]
    pos += 1
    answers = []
    for _ in range(t):
        n, m = nums[pos], nums[pos + 1]
        pos += 2
        adj = [0] * n
        for _ in range(m):
            u, v = nums[pos], nums[pos + 1]
            pos += 2
            if u != v:
                adj[u] |= 1 << v
                adj[v] |= 1 << u
        answers.append(str(solve_graph(n, adj)))
    os.makedirs(out_dir, exist_ok=True)
    out_name = name[:-3] + ".out"
    with open(os.path.join(out_dir, out_name), "w") as fh:
        fh.write("\n".join(answers) + "\n")


if __name__ == "__main__":
    main()
