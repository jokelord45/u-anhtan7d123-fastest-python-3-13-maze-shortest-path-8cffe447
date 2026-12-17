"""Fastest maze shortest-path solver.

Reads every maze in the single /input/<id>.in file (mazes separated by one
empty line) and writes one answer per maze to /output/<id>.out: the number
of moves in a shortest S-to-E path, or -1 when E is unreachable.

Strategy, chosen per maze from its size, wall density and the Manhattan
distance between S and E:

* No walls at all: the answer is the Manhattan distance.
* Large, sparse mazes (wall density <= 16%, or a pillar lattice with no
  two walls side by side): A* with the Manhattan heuristic, which walks
  almost straight to E. A quick flood from E first catches a tiny enclosed
  exit region, and an expansion cap falls back to bidirectional BFS when
  the heuristic misleads (a long wall with one far gap), so the worst case
  stays bounded.
* Everything else (perfect/looped mazes, corridors, dense random walls):
  bidirectional breadth-first search, always expanding the smaller
  frontier one whole level at a time. The first level that touches the
  other side's visited cells gives the exact distance: with radii da and
  db and no touch so far, any path is longer than da + db, and the touch
  itself is a path of da + db once the expanding side's new radius is
  counted.

The grid is one bytearray in file order (stride = columns + 1, the newline
bytes and one padding row top and bottom all become walls, so neighbour
offsets +-1 and +-stride never wrap). Cell bytes: 0 wall, 1 visited from
S, 2 visited from E, 3 open and unvisited, which keeps the BFS hot loop
to a single comparison for the common cases.
"""

import heapq
import os

# Translate table: '#' and '\n' -> 0 (wall), everything else -> 3 (open).
_ENC = bytes(0 if i in (35, 10) else 3 for i in range(256))


def _bidir_bfs(grid, width, start, goal):
    """Bidirectional BFS on an encoded grid; exact shortest distance or -1."""
    grid[start] = 1
    grid[goal] = 2
    front_a = [start]
    front_b = [goal]
    dist_a = dist_b = 0
    g = grid
    w = width
    while front_a and front_b:
        if len(front_a) <= len(front_b):
            dist_a += 1
            new = []
            append = new.append
            for p in front_a:
                n = p - 1
                v = g[n]
                if v > 2:
                    g[n] = 1
                    append(n)
                elif v == 2:
                    return dist_a + dist_b
                n = p + 1
                v = g[n]
                if v > 2:
                    g[n] = 1
                    append(n)
                elif v == 2:
                    return dist_a + dist_b
                n = p - w
                v = g[n]
                if v > 2:
                    g[n] = 1
                    append(n)
                elif v == 2:
                    return dist_a + dist_b
                n = p + w
                v = g[n]
                if v > 2:
                    g[n] = 1
                    append(n)
                elif v == 2:
                    return dist_a + dist_b
            front_a = new
        else:
            dist_b += 1
            new = []
            append = new.append
            for p in front_b:
                n = p - 1
                v = g[n]
                if v > 2:
                    g[n] = 2
                    append(n)
                elif v == 1:
                    return dist_a + dist_b
                n = p + 1
                v = g[n]
                if v > 2:
                    g[n] = 2
                    append(n)
                elif v == 1:
                    return dist_a + dist_b
                n = p - w
                v = g[n]
                if v > 2:
                    g[n] = 2
                    append(n)
                elif v == 1:
                    return dist_a + dist_b
                n = p + w
                v = g[n]
                if v > 2:
                    g[n] = 2
                    append(n)
                elif v == 1:
                    return dist_a + dist_b
            front_b = new
    return -1


def _astar_capped(grid, width, start, goal, cap):
    """A* with the Manhattan heuristic; None if the expansion cap is hit.

    Heap entries are (f, -g, cell, row, col): on an f tie the larger g
    (smaller remaining heuristic) pops first, which keeps the search
    walking toward the goal instead of widening. A neighbour's f is the
    current f or f + 2, since g grows by 1 and the Manhattan distance
    changes by exactly 1, so no abs() calls are needed in the hot loop.
    """
    goal_row, goal_col = divmod(goal, width)
    start_row, start_col = divmod(start, width)
    gscore = [-1] * len(grid)
    gscore[start] = 0
    heap = [(abs(start_row - goal_row) + abs(start_col - goal_col),
             0, start, start_row, start_col)]
    push = heapq.heappush
    pop = heapq.heappop
    g = grid
    gs = gscore
    w = width
    expansions = 0
    while heap:
        f, neg_g, p, r, c = pop(heap)
        dist = -neg_g
        if p == goal:
            return dist
        if dist != gs[p]:
            continue
        expansions += 1
        if expansions > cap:
            return None
        nd = dist + 1
        # gscore is checked before the grid: most neighbours of an expanded
        # cell are already scored, and those fail on the first comparison.
        n = p - 1
        if (gs[n] < 0 or nd < gs[n]) and g[n]:
            gs[n] = nd
            push(heap, (f if c > goal_col else f + 2, -nd, n, r, c - 1))
        n = p + 1
        if (gs[n] < 0 or nd < gs[n]) and g[n]:
            gs[n] = nd
            push(heap, (f if c < goal_col else f + 2, -nd, n, r, c + 1))
        n = p - w
        if (gs[n] < 0 or nd < gs[n]) and g[n]:
            gs[n] = nd
            push(heap, (f if r > goal_row else f + 2, -nd, n, r - 1, c))
        n = p + w
        if (gs[n] < 0 or nd < gs[n]) and g[n]:
            gs[n] = nd
            push(heap, (f if r < goal_row else f + 2, -nd, n, r + 1, c))
    return -1


def _exit_region_check(grid, width, start, goal, limit=2048):
    """Flood from the goal over at most `limit` cells.

    Returns the exact distance if the flood reaches the start, -1 if the
    goal's whole region is smaller than the limit and never reaches the
    start, or None when the region is bigger than the limit (no verdict).
    """
    seen = bytearray(len(grid))
    seen[goal] = 1
    front = [goal]
    count = 1
    dist = 0
    g = grid
    w = width
    while front and count <= limit:
        dist += 1
        new = []
        append = new.append
        for p in front:
            for n in (p - 1, p + 1, p - w, p + w):
                if n == start:
                    return dist
                if g[n] > 2 and not seen[n]:
                    seen[n] = 1
                    append(n)
                    count += 1
        front = new
    if not front:
        return -1
    return None


def _pillar_lattice(chunk):
    """True when sampled slices hold no two walls side by side.

    A lattice of single-cell pillars has no '##' anywhere; random walls
    at the same density almost surely show one in the first slice, so
    sampling the start, middle and end is enough to tell them apart.
    """
    n = len(chunk)
    if chunk[:4096].count(b"##"):
        return False
    mid = n // 2
    if chunk[mid:mid + 4096].count(b"##"):
        return False
    if chunk[-4096:].count(b"##"):
        return False
    return True


def solve(chunk):
    """Shortest S-to-E distance for one maze given as raw bytes."""
    cols = chunk.find(b"\n")
    if cols < 0:
        cols = len(chunk)
    width = cols + 1
    size = len(chunk)
    s = chunk.find(b"S")
    e = chunk.find(b"E")
    s_row, s_col = divmod(s, width)
    e_row, e_col = divmod(e, width)
    manhattan = abs(s_row - e_row) + abs(s_col - e_col)
    walls = chunk.count(35)
    if walls == 0:
        return manhattan
    grid = bytearray(width) + bytearray(chunk.translate(_ENC)) + bytearray(width)
    start = s + width
    goal = e + width
    if size >= 16384 and manhattan >= 80 and (
            walls * 100 <= size * 16
            or (walls * 100 <= size * 35 and _pillar_lattice(chunk))):
        verdict = _exit_region_check(grid, width, start, goal)
        if verdict is not None:
            return verdict
        cap = 14 * manhattan + 4096
        if cap > size // 3:
            cap = size // 3
        answer = _astar_capped(grid, width, start, goal, cap)
        if answer is not None:
            return answer
    return _bidir_bfs(grid, width, start, goal)


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    name = os.listdir(in_dir)[0]
    with open(os.path.join(in_dir, name), "rb") as fh:
        data = fh.read()
    answers = [str(solve(chunk)) for chunk in data.rstrip(b"\n").split(b"\n\n")]
    out_name = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
    out_path = os.path.join(out_dir, out_name)
    with open(out_path, "wb") as fh:
        fh.write(("\n".join(answers) + "\n").encode())
    os.chmod(out_path, 0o644)


if __name__ == "__main__":
    main()
