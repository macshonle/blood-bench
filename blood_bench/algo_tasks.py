"""Deep-cut pseudocode-to-Blood v0.0.28 tasks (6 eval + 6 train).

Decouples parametric algorithmic memory from Blood language mastery: each prompt
supplies crisp language-agnostic pseudocode plus the exact Blood v0.0.28 public
interface, testing the "Frontier plan -> Local Blood build" workflow.
"""

from __future__ import annotations

from .schema import Split, Task, TaskFamily

ALGO_EVAL_TASKS: tuple[Task, ...] = (
    # ------------------------------------------------------------------
    # EVAL SPLIT — 6 deep-cut algorithms (incl. BWT and rANS compression)
    # ------------------------------------------------------------------
    Task(
        id="eval-algo-kmp",
        split=Split.EVAL,
        family=TaskFamily.ALGO_PSEUDOCODE,
        title="KMP prefix function and exact byte-slice search",
        provenance="Pseudocode-to-Blood suite: Knuth-Morris-Pratt (1977)",
        prompt=(
            "Translate the following Knuth-Morris-Pratt pseudocode into Blood `v0.0.28` under `namespace bench_task`.\n"
            "Pseudocode:\n"
            "1. `kmp_prefix(pat)`: create zero-filled array `pi` of length `|pat|`. Set `k = 0`. "
            "For `i` from `1` to `|pat| - 1`: while `k > 0` and `pat[k] != pat[i]`, set `k = pi[k - 1]`. "
            "If `pat[k] == pat[i]`, increment `k`. Set `pi[i] = k`. Return `pi`.\n"
            "2. `kmp_find_all(text, pat)`: if `pat` is empty or `|pat| > |text|`, return empty `Vec<u64>`. "
            "Compute `pi = kmp_prefix(pat)` and set `q = 0`. For `i` from `0` to `|text| - 1`: "
            "while `q > 0` and `pat[q] != text[i]`, set `q = pi[q - 1]`. "
            "If `pat[q] == text[i]`, increment `q`. "
            "If `q == |pat|`, push `i + 1 - |pat|` to `matches` and set `q = pi[q - 1]`. Return `matches`."
        ),
        signature_hint=(
            "namespace bench_task\n"
            "pub fn kmp_prefix(pat: [u8]) -> Vec<u64>\n"
            "pub fn kmp_find_all(text: [u8], pat: [u8]) -> Vec<u64>"
        ),
        test_harness=(
            'test "kmp prefix and search" {\n'
            "    let pat: Vec<u8> = [97, 98, 97, 98, 97, 99]\n"
            "    let want_pi: Vec<u64> = [0, 0, 1, 2, 3, 0]\n"
            "    assert kmp_prefix(pat) == want_pi\n"
            "    let text: Vec<u8> = [97, 98, 97, 98, 97, 98, 97, 99, 97, 98, 97, 98, 97, 99]\n"
            "    let want_pos: Vec<u64> = [2, 8]\n"
            "    assert kmp_find_all(text, pat) == want_pos\n"
            "    let rep_t: Vec<u8> = [97, 97, 97, 97]\n"
            "    let rep_p: Vec<u8> = [97, 97]\n"
            "    let want_rep: Vec<u64> = [0, 1, 2]\n"
            "    assert kmp_find_all(rep_t, rep_p) == want_rep\n"
            "    let empty_p: Vec<u8> = []\n"
            "    assert kmp_find_all(text, empty_p).is_empty()\n"
            "    let short_t: Vec<u8> = [97, 98]\n"
            "    assert kmp_find_all(short_t, pat).is_empty()\n"
            "}\n"
        ),
        reference_solution=(
            "namespace bench_task\n\n"
            "pub fn kmp_prefix(pat: [u8]) -> Vec<u64> {\n"
            "    let n = pat.len()\n"
            "    let pi: Vec<u64> = []\n"
            "    for _ in 0..n { pi.push(0) }\n"
            "    let k: u64 = 0\n"
            "    for i in 1..n {\n"
            "        while k > 0 && pat[k] != pat[i] {\n"
            "            k = pi[k - 1]\n"
            "        }\n"
            "        if pat[k] == pat[i] {\n"
            "            k += 1\n"
            "        }\n"
            "        pi[i] = k\n"
            "    }\n"
            "    pi\n"
            "}\n\n"
            "pub fn kmp_find_all(text: [u8], pat: [u8]) -> Vec<u64> {\n"
            "    let out: Vec<u64> = []\n"
            "    let m = pat.len()\n"
            "    let n = text.len()\n"
            "    if m == 0 || m > n { return out }\n"
            "    let pi = kmp_prefix(pat)\n"
            "    let q: u64 = 0\n"
            "    for i in 0..n {\n"
            "        while q > 0 && pat[q] != text[i] {\n"
            "            q = pi[q - 1]\n"
            "        }\n"
            "        if pat[q] == text[i] {\n"
            "            q += 1\n"
            "        }\n"
            "        if q == m {\n"
            "            out.push(i + 1 - m)\n"
            "            q = pi[q - 1]\n"
            "        }\n"
            "    }\n"
            "    out\n"
            "}\n"
        ),
        required_signatures=(
            "pub fn kmp_prefix(pat: [u8]) -> Vec<u64>",
            "pub fn kmp_find_all(text: [u8], pat: [u8]) -> Vec<u64>",
        ),
        tags=("eval", "pseudocode", "string"),
    ),
    Task(
        id="eval-algo-fenwick",
        split=Split.EVAL,
        family=TaskFamily.ALGO_PSEUDOCODE,
        title="1-based Fenwick Tree (Binary Indexed Tree)",
        provenance="Pseudocode-to-Blood suite: Fenwick (1994) BIT with PosIdx refinement",
        prompt=(
            "Translate this 1-based Fenwick Tree (Binary Indexed Tree) pseudocode into Blood `v0.0.28`.\n"
            "Pseudocode:\n"
            "- Define `pub type PosIdx = u64 where self >= 1` and `pub struct Fenwick { size: u64, tree: Vec<i64> }`.\n"
            "- Helper `lowbit(x)`: for `x >= 1`, `x - (x & (x - 1))` (avoids unsigned negation underflow).\n"
            "- `bit_new(n)`: allocate `tree` with `n + 1` zeros and `size = n`.\n"
            "- `bit_add(mut ft, idx: PosIdx, delta)`: set `i = idx`; while `i <= ft.size`, add `delta` to `ft.tree[i]` and advance `i += lowbit(i)`.\n"
            "- `bit_prefix(ft, idx)`: set `i = min(idx, ft.size)`, `acc = 0`; while `i > 0`, add `ft.tree[i]` to `acc` and set `i -= lowbit(i)`. Return `acc`.\n"
            "- `bit_range(ft, lo: PosIdx, hi: PosIdx)`: if `lo > hi`, return `0`; else return `bit_prefix(ft, hi) - bit_prefix(ft, lo - 1)`."
        ),
        signature_hint=(
            "namespace bench_task\n"
            "pub type PosIdx = u64 where self >= 1\n"
            "pub struct Fenwick { size: u64, tree: Vec<i64> }\n"
            "pub fn bit_new(n: u64) -> Fenwick\n"
            "pub fn bit_add(mut ft: Fenwick, idx: PosIdx, delta: i64)\n"
            "pub fn bit_prefix(ft: Fenwick, idx: u64) -> i64\n"
            "pub fn bit_range(ft: Fenwick, lo: PosIdx, hi: PosIdx) -> i64"
        ),
        test_harness=(
            'test "fenwick point update and range sum" {\n'
            "    let ft = bit_new(6)\n"
            "    bit_add(mut ft, 1, 3)\n"
            "    bit_add(mut ft, 2, -1)\n"
            "    bit_add(mut ft, 4, 7)\n"
            "    bit_add(mut ft, 6, 5)\n"
            "    assert bit_prefix(ft, 0) == 0\n"
            "    assert bit_prefix(ft, 4) == 9\n"
            "    assert bit_range(ft, 2, 6) == 11\n"
            "    assert bit_range(ft, 5, 2) == 0\n"
            "    bit_add(mut ft, 2, 4)\n"
            "    assert bit_range(ft, 1, 3) == 6\n"
            "}\n"
        ),
        reference_solution=(
            "namespace bench_task\n\n"
            "pub type PosIdx = u64 where self >= 1\n"
            "pub struct Fenwick { size: u64, tree: Vec<i64> }\n\n"
            "priv fn lowbit(x: u64) -> u64 {\n"
            "    x - (x & (x - 1))\n"
            "}\n\n"
            "pub fn bit_new(n: u64) -> Fenwick {\n"
            "    let t: Vec<i64> = []\n"
            "    for _ in 0..(n + 1) { t.push(0) }\n"
            "    Fenwick { size: n, tree: t }\n"
            "}\n\n"
            "pub fn bit_add(mut ft: Fenwick, idx: PosIdx, delta: i64) {\n"
            "    let i: u64 = idx\n"
            "    while i <= ft.size {\n"
            "        ft.tree[i] += delta\n"
            "        i += lowbit(i)\n"
            "    }\n"
            "}\n\n"
            "pub fn bit_prefix(ft: Fenwick, idx: u64) -> i64 {\n"
            "    let i: u64 = if idx > ft.size { ft.size } else { idx }\n"
            "    let acc: i64 = 0\n"
            "    while i > 0 {\n"
            "        acc += ft.tree[i]\n"
            "        i -= lowbit(i)\n"
            "    }\n"
            "    acc\n"
            "}\n\n"
            "pub fn bit_range(ft: Fenwick, lo: PosIdx, hi: PosIdx) -> i64 {\n"
            "    if lo > hi { return 0 }\n"
            "    bit_prefix(ft, hi) - bit_prefix(ft, lo - 1)\n"
            "}\n"
        ),
        negative_compile_cases=(
            'test "reject bit zero index" { let ft = bit_new(4); bit_add(mut ft, 0, 1) }',
        ),
        required_signatures=(
            "pub type PosIdx",
            "pub struct Fenwick",
            "pub fn bit_new(n: u64) -> Fenwick",
            "pub fn bit_add(mut ft: Fenwick, idx: PosIdx, delta: i64)",
            "pub fn bit_prefix(ft: Fenwick, idx: u64) -> i64",
            "pub fn bit_range(ft: Fenwick, lo: PosIdx, hi: PosIdx) -> i64",
        ),
        tags=("eval", "pseudocode", "fenwick", "where"),
    ),
    Task(
        id="eval-algo-dsu",
        required_signatures=(
            "pub struct DSU",
            "pub fn dsu_new(n: u64) -> DSU",
            "pub fn dsu_find(mut d: DSU, x: u64) -> u64",
            "pub fn dsu_union(mut d: DSU, a: u64, b: u64) -> bool",
            "pub fn dsu_connected(mut d: DSU, a: u64, b: u64) -> bool",
        ),
        split=Split.EVAL,
        family=TaskFamily.ALGO_PSEUDOCODE,
        title="Disjoint-Set Union with path halving and union by rank",
        provenance="Pseudocode-to-Blood suite: Tarjan Union-Find",
        prompt=(
            "Translate this Disjoint-Set Union (Union-Find) pseudocode into Blood `v0.0.28`.\n"
            "Pseudocode:\n"
            "- `pub struct DSU { parent: Vec<u64>, rank: Vec<u64>, components: u64 }`.\n"
            "- `dsu_new(n)`: `parent[i] = i` and `rank[i] = 0` for `i in 0..n`; `components = n`.\n"
            "- `dsu_find(mut d, x)`: iterative path halving—while `d.parent[x] != x`, set `d.parent[x] = d.parent[d.parent[x]]` and `x = d.parent[x]`. Return `x`.\n"
            "- `dsu_union(mut d, a, b)`: find roots `ra = dsu_find(mut d, a)`, `rb = dsu_find(mut d, b)`. "
            "If `ra == rb`, return `false`. Otherwise attach the lower-rank root under the higher-rank root "
            "(incrementing the surviving root's rank on a tie), decrement `d.components`, and return `true`.\n"
            "- `dsu_connected(mut d, a, b)`: return `dsu_find(mut d, a) == dsu_find(mut d, b)`."
        ),
        signature_hint=(
            "namespace bench_task\n"
            "pub struct DSU { parent: Vec<u64>, rank: Vec<u64>, components: u64 }\n"
            "pub fn dsu_new(n: u64) -> DSU\n"
            "pub fn dsu_find(mut d: DSU, x: u64) -> u64\n"
            "pub fn dsu_union(mut d: DSU, a: u64, b: u64) -> bool\n"
            "pub fn dsu_connected(mut d: DSU, a: u64, b: u64) -> bool"
        ),
        test_harness=(
            'test "dsu union find and components" {\n'
            "    let d = dsu_new(5)\n"
            "    assert d.components == 5\n"
            "    assert dsu_union(mut d, 0, 1)\n"
            "    assert dsu_union(mut d, 1, 2)\n"
            "    assert !dsu_union(mut d, 0, 2)\n"
            "    assert dsu_connected(mut d, 0, 2)\n"
            "    assert !dsu_connected(mut d, 0, 3)\n"
            "    assert d.components == 3\n"
            "    assert dsu_union(mut d, 3, 4)\n"
            "    assert dsu_union(mut d, 2, 4)\n"
            "    assert d.components == 1\n"
            "    assert dsu_connected(mut d, 0, 4)\n"
            "}\n"
        ),
        reference_solution=(
            "namespace bench_task\n\n"
            "pub struct DSU { parent: Vec<u64>, rank: Vec<u64>, components: u64 }\n\n"
            "pub fn dsu_new(n: u64) -> DSU {\n"
            "    let p: Vec<u64> = []\n"
            "    let r: Vec<u64> = []\n"
            "    for i in 0..n {\n"
            "        p.push(i)\n"
            "        r.push(0)\n"
            "    }\n"
            "    DSU { parent: p, rank: r, components: n }\n"
            "}\n\n"
            "pub fn dsu_find(mut d: DSU, x: u64) -> u64 {\n"
            "    let cur = x\n"
            "    while d.parent[cur] != cur {\n"
            "        let gp = d.parent[d.parent[cur]]\n"
            "        d.parent[cur] = gp\n"
            "        cur = gp\n"
            "    }\n"
            "    cur\n"
            "}\n\n"
            "pub fn dsu_union(mut d: DSU, a: u64, b: u64) -> bool {\n"
            "    let ra = dsu_find(mut d, a)\n"
            "    let rb = dsu_find(mut d, b)\n"
            "    if ra == rb { return false }\n"
            "    if d.rank[ra] < d.rank[rb] {\n"
            "        d.parent[ra] = rb\n"
            "    } else if d.rank[ra] > d.rank[rb] {\n"
            "        d.parent[rb] = ra\n"
            "    } else {\n"
            "        d.parent[rb] = ra\n"
            "        d.rank[ra] += 1\n"
            "    }\n"
            "    d.components -= 1\n"
            "    true\n"
            "}\n\n"
            "pub fn dsu_connected(mut d: DSU, a: u64, b: u64) -> bool {\n"
            "    dsu_find(mut d, a) == dsu_find(mut d, b)\n"
            "}\n"
        ),
        tags=("eval", "pseudocode", "dsu", "mut"),
    ),
    Task(
        id="eval-algo-kahn-topo",
        split=Split.EVAL,
        family=TaskFamily.ALGO_PSEUDOCODE,
        title="Lexicographically smallest Kahn topological sort",
        provenance="Pseudocode-to-Blood suite: Kahn (1962) DAG ordering with cycle check",
        prompt=(
            "Translate this deterministic Kahn's Topological Sort pseudocode into Blood `v0.0.28`.\n"
            "Pseudocode:\n"
            "- `@derive(Copy, std.Eq) pub struct DagEdge { pub src: u64, pub dst: u64 }`.\n"
            "- `kahn_topo(n, edges)`: vertices are `0..n`. Initialize `indeg[0..n] = 0` and `used[0..n] = false`. "
            "For each edge `(u, v)` with `u < n && v < n`, increment `indeg[v]`.\n"
            "- Repeat `n` times: scan `v` from `0` to `n - 1` to pick the smallest `v` with `!used[v] && indeg[v] == 0`. "
            "If no such `v` exists, a cycle is present—return `.None`. "
            "Otherwise mark `used[v] = true`, push `v` to `order`, and for every edge `(u, w)` with `u == v && w < n`, decrement `indeg[w]`.\n"
            "- Return `.Some(order)`."
        ),
        signature_hint=(
            "namespace bench_task\n"
            "@derive(Copy, std.Eq)\n"
            "pub struct DagEdge { pub src: u64, pub dst: u64 }\n"
            "pub fn kahn_topo(n: u64, edges: [DagEdge]) -> Option<Vec<u64>>"
        ),
        test_harness=(
            'test "kahn topo dag and cycle" {\n'
            "    let edges: Vec<DagEdge> = [\n"
            "        DagEdge { src: 2, dst: 3 },\n"
            "        DagEdge { src: 0, dst: 2 },\n"
            "        DagEdge { src: 1, dst: 2 },\n"
            "        DagEdge { src: 1, dst: 3 },\n"
            "    ]\n"
            "    let want: Vec<u64> = [0, 1, 2, 3]\n"
            "    assert kahn_topo(4, edges) == .Some(want)\n"
            "    let cyc: Vec<DagEdge> = [\n"
            "        DagEdge { src: 0, dst: 1 },\n"
            "        DagEdge { src: 1, dst: 2 },\n"
            "        DagEdge { src: 2, dst: 0 },\n"
            "    ]\n"
            "    assert kahn_topo(3, cyc) == .None\n"
            "}\n"
        ),
        reference_solution=(
            "namespace bench_task\n\n"
            "@derive(Copy, std.Eq)\n"
            "pub struct DagEdge { pub src: u64, pub dst: u64 }\n\n"
            "pub fn kahn_topo(n: u64, edges: [DagEdge]) -> Option<Vec<u64>> {\n"
            "    let indeg: Vec<u64> = []\n"
            "    let used: Vec<bool> = []\n"
            "    for _ in 0..n {\n"
            "        indeg.push(0)\n"
            "        used.push(false)\n"
            "    }\n"
            "    for e in edges {\n"
            "        if e.src < n && e.dst < n {\n"
            "            indeg[e.dst] += 1\n"
            "        }\n"
            "    }\n"
            "    let order: Vec<u64> = []\n"
            "    for _ in 0..n {\n"
            "        let pick: Option<u64> = .None\n"
            "        for v in 0..n {\n"
            "            if !used[v] && indeg[v] == 0 {\n"
            "                pick = .Some(v)\n"
            "                break\n"
            "            }\n"
            "        }\n"
            "        let .Some(u) = pick else {\n"
            "            return .None\n"
            "        }\n"
            "        used[u] = true\n"
            "        order.push(u)\n"
            "        for e in edges {\n"
            "            if e.src == u && e.dst < n {\n"
            "                indeg[e.dst] -= 1\n"
            "            }\n"
            "        }\n"
            "    }\n"
            "    .Some(order)\n"
            "}\n"
        ),
        required_signatures=(
            "pub struct DagEdge",
            "pub fn kahn_topo(n: u64, edges: [DagEdge]) -> Option<Vec<u64>>",
        ),
        hidden_test_harness=(
            'test "dependency reverses vertex order" {\n'
            "    let edges: Vec<DagEdge> = [DagEdge { src: 1, dst: 0 }]\n"
            "    let want: Vec<u64> = [1, 0]\n"
            "    assert kahn_topo(2, edges) == .Some(want)\n"
            "}\n"
        ),
        tags=("eval", "pseudocode", "graph"),
    ),
    Task(
        id="eval-algo-bwt",
        split=Split.EVAL,
        family=TaskFamily.ALGO_PSEUDOCODE,
        title="Burrows-Wheeler Transform and LF-mapping inverse",
        provenance="Pseudocode-to-Blood suite: Burrows & Wheeler (1994) lossless block transform",
        prompt=(
            "Translate this Burrows-Wheeler Transform (BWT) and exact LF-mapping inverse pseudocode into Blood `v0.0.28`.\n"
            "Pseudocode:\n"
            "- `pub struct BwtBlock { pub primary_idx: u64, pub last_col: Vec<u8> }`.\n"
            "- `bwt_encode(data)`: let `n = |data|`. If `n == 0`, return `BwtBlock { primary_idx: 0, last_col: [] }`. "
            "Create rotation indices `rot = [0, 1, ..., n - 1]`. Sort `rot` (e.g. insertion sort) comparing rotation `a` vs `b` "
            "lexicographically by `data[(a + k) % n]` vs `data[(b + k) % n]` for `k in 0..n` (tie-break by `a < b`). "
            "Build `last_col[i] = data[(rot[i] + n - 1) % n]`, and record `primary_idx = i` where `rot[i] == 0`.\n"
            "- `bwt_decode(block)`: let `L = block.last_col`, `n = |L|`. If `n == 0`, return `[]`. "
            "Count byte frequencies `counts[0..256]` over `L`. Compute starting offsets `starts[0..256]` as exclusive prefix sums of `counts`. "
            "Build `lf[0..n]` by scanning `i in 0..n`: `b = L[i].to_u64()`, `lf[i] = starts[b] + seen[b]`, `seen[b] += 1`. "
            "Reconstruct backwards into `rev`: set `row = block.primary_idx`; repeat `n` times: push `L[row]`, set `row = lf[row]`. "
            "Reverse `rev` to return the original byte vector."
        ),
        signature_hint=(
            "namespace bench_task\n"
            "pub struct BwtBlock { pub primary_idx: u64, pub last_col: Vec<u8> }\n"
            "pub fn bwt_encode(data: [u8]) -> BwtBlock\n"
            "pub fn bwt_decode(block: BwtBlock) -> Vec<u8>"
        ),
        test_harness=(
            'test "bwt banana and round-trip" {\n'
            "    // \"banana\" -> last_col = \"nnbaaa\", primary_idx = 3\n"
            "    let banana: Vec<u8> = [98, 97, 110, 97, 110, 97]\n"
            "    let enc = bwt_encode(banana)\n"
            "    let want_col: Vec<u8> = [110, 110, 98, 97, 97, 97]\n"
            "    assert enc.primary_idx == 3\n"
            "    assert enc.last_col == want_col\n"
            "    assert bwt_decode(enc) == banana\n"
            "    let miss: Vec<u8> = [109, 105, 115, 115, 105, 115, 115, 105, 112, 112, 105]\n"
            "    assert bwt_decode(bwt_encode(miss)) == miss\n"
            "    let empty: Vec<u8> = []\n"
            "    assert bwt_decode(bwt_encode(empty)).is_empty()\n"
            "}\n"
        ),
        reference_solution=(
            "namespace bench_task\n\n"
            "pub struct BwtBlock { pub primary_idx: u64, pub last_col: Vec<u8> }\n\n"
            "priv fn rot_less(data: [u8], a: u64, b: u64) -> bool {\n"
            "    let n = data.len()\n"
            "    for k in 0..n {\n"
            "        let ba = data[(a + k) % n]\n"
            "        let bb = data[(b + k) % n]\n"
            "        if ba != bb { return ba < bb }\n"
            "    }\n"
            "    a < b\n"
            "}\n\n"
            "pub fn bwt_encode(data: [u8]) -> BwtBlock {\n"
            "    let n = data.len()\n"
            "    if n == 0 {\n"
            "        return BwtBlock { primary_idx: 0, last_col: [] }\n"
            "    }\n"
            "    let rot: Vec<u64> = []\n"
            "    for i in 0..n { rot.push(i) }\n"
            "    for i in 1..n {\n"
            "        let key = rot[i]\n"
            "        let j = i\n"
            "        while j > 0 && rot_less(data, key, rot[j - 1]) {\n"
            "            rot[j] = rot[j - 1]\n"
            "            j -= 1\n"
            "        }\n"
            "        rot[j] = key\n"
            "    }\n"
            "    let last_col: Vec<u8> = []\n"
            "    let primary: u64 = 0\n"
            "    for i in 0..n {\n"
            "        let r = rot[i]\n"
            "        if r == 0 { primary = i }\n"
            "        last_col.push(data[(r + n - 1) % n])\n"
            "    }\n"
            "    BwtBlock { primary_idx: primary, last_col }\n"
            "}\n\n"
            "pub fn bwt_decode(block: BwtBlock) -> Vec<u8> {\n"
            "    let n = block.last_col.len()\n"
            "    if n == 0 { return [] }\n"
            "    let counts: Vec<u64> = []\n"
            "    let starts: Vec<u64> = []\n"
            "    let seen: Vec<u64> = []\n"
            "    for _ in 0..256 {\n"
            "        counts.push(0)\n"
            "        starts.push(0)\n"
            "        seen.push(0)\n"
            "    }\n"
            "    for b in block.last_col {\n"
            "        counts[b.to_u64()] += 1\n"
            "    }\n"
            "    let acc: u64 = 0\n"
            "    for c in 0..256 {\n"
            "        starts[c] = acc\n"
            "        acc += counts[c]\n"
            "    }\n"
            "    let lf: Vec<u64> = []\n"
            "    for i in 0..n {\n"
            "        let b = block.last_col[i].to_u64()\n"
            "        lf.push(starts[b] + seen[b])\n"
            "        seen[b] += 1\n"
            "    }\n"
            "    let rev: Vec<u8> = []\n"
            "    let row = block.primary_idx\n"
            "    for _ in 0..n {\n"
            "        rev.push(block.last_col[row])\n"
            "        row = lf[row]\n"
            "    }\n"
            "    let out: Vec<u8> = []\n"
            "    let idx = n\n"
            "    while idx > 0 {\n"
            "        idx -= 1\n"
            "        out.push(rev[idx])\n"
            "    }\n"
            "    out\n"
            "}\n"
        ),
        required_signatures=(
            "pub struct BwtBlock",
            "pub fn bwt_encode(data: [u8]) -> BwtBlock",
            "pub fn bwt_decode(block: BwtBlock) -> Vec<u8>",
        ),
        tags=("eval", "pseudocode", "compression", "bwt"),
    ),
    Task(
        id="eval-algo-rans",
        split=Split.EVAL,
        family=TaskFamily.ALGO_PSEUDOCODE,
        title="Range Asymmetric Numeral Systems (rANS) codec",
        provenance="Pseudocode-to-Blood suite: Duda (2014) 32-bit rANS with 16-bit renormalization",
        prompt=(
            "Translate this static-table 32-bit Range ANS (rANS) codec pseudocode into Blood `v0.0.28`.\n"
            "Pseudocode:\n"
            "- Define `pub type PosFreq = u64 where self >= 1`, "
            "`pub struct RansStream { pub state: u64, pub words: Vec<u16> }`, and "
            "`@derive(std.Eq, Copy) pub struct RansSym { pub freq: PosFreq, pub cum: u64 }`.\n"
            "- Constants: `RANS_L = 1 << 16` (`65536`), `scale = 1 << scale_bits` (caller ensures sum of `freq` == `scale` and `scale_bits <= 12`).\n"
            "- `rans_encode(syms, table, scale_bits)`: initialize `state = RANS_L` and empty `words: Vec<u16>`. "
            "Encode symbols in **reverse** order (`i` from `|syms| - 1` down to `0`): "
            "let `sym = table[syms[i].to_u64()]`, `x_max = ((RANS_L >> scale_bits) << 16) * sym.freq`. "
            "While `state >= x_max`: push `(state & 65535).to_u16()` to `words` and shift `state >>= 16`. "
            "Update `state = ((state / sym.freq) << scale_bits) + (state % sym.freq) + sym.cum`. "
            "Return `RansStream { state, words }`.\n"
            "- `rans_decode(stream, count, table, scale_bits)`: initialize `state = stream.state`, `pos = stream.words.len()`, "
            "`mask = (1 << scale_bits) - 1`, and empty `out: Vec<u8>`. "
            "Repeat `count` times: let `slot = state & mask`; find symbol index `s` in `0..|table|` where "
            "`table[s].cum <= slot && slot < table[s].cum + table[s].freq`. Push `s.to_u8()` to `out`. "
            "Update `state = table[s].freq * (state >> scale_bits) + slot - table[s].cum`. "
            "Renormalize: while `state < RANS_L && pos > 0`, decrement `pos` and set `state = (state << 16) | stream.words[pos].to_u64()`. "
            "Return `out`."
        ),
        signature_hint=(
            "namespace bench_task\n"
            "pub type PosFreq = u64 where self >= 1\n"
            "pub struct RansStream { pub state: u64, pub words: Vec<u16> }\n"
            "@derive(std.Eq, Copy)\n"
            "pub struct RansSym { pub freq: PosFreq, pub cum: u64 }\n"
            "pub fn rans_encode(syms: [u8], table: [RansSym], scale_bits: u64) -> RansStream\n"
            "pub fn rans_decode(stream: RansStream, count: u64, table: [RansSym], scale_bits: u64) -> Vec<u8>"
        ),
        test_harness=(
            'test "rans encode decode round-trip" {\n'
            "    // scale_bits = 4 => scale = 16; frequencies [10, 4, 2]\n"
            "    let table: Vec<RansSym> = [\n"
            "        RansSym { freq: 10, cum: 0 },\n"
            "        RansSym { freq: 4, cum: 10 },\n"
            "        RansSym { freq: 2, cum: 14 },\n"
            "    ]\n"
            "    let msg: Vec<u8> = [0, 0, 1, 0, 2, 0, 0, 1, 1, 0, 2, 0, 0, 0, 1, 0, 2, 2, 0, 0]\n"
            "    let encoded = rans_encode(msg, table, 4)\n"
            "    let want_words: Vec<u16> = [36116]\n"
            "    assert encoded.state == 295142915\n"
            "    assert encoded.words == want_words\n"
            "    let decoded = rans_decode(encoded, msg.len(), table, 4)\n"
            "    assert decoded == msg\n"
            "    let empty: Vec<u8> = []\n"
            "    let enc_empty = rans_encode(empty, table, 4)\n"
            "    assert enc_empty.state == 65536\n"
            "    assert enc_empty.words.is_empty()\n"
            "    assert rans_decode(enc_empty, 0, table, 4).is_empty()\n"
            "}\n"
        ),
        reference_solution=(
            "namespace bench_task\n\n"
            "pub type PosFreq = u64 where self >= 1\n\n"
            "@derive(Copy, std.Eq)\n"
            "pub struct RansSym { pub freq: PosFreq, pub cum: u64 }\n\n"
            "pub struct RansStream { pub state: u64, pub words: Vec<u16> }\n\n"
            "pub fn rans_encode(syms: [u8], table: [RansSym], scale_bits: u64) -> RansStream {\n"
            "    let rans_l: u64 = 65536\n"
            "    let state: u64 = rans_l\n"
            "    let words: Vec<u16> = []\n"
            "    let i = syms.len()\n"
            "    while i > 0 {\n"
            "        i -= 1\n"
            "        let sym = table[syms[i].to_u64()]\n"
            "        let x_max = ((rans_l >> scale_bits) << 16) * sym.freq\n"
            "        while state >= x_max {\n"
            "            words.push((state & 65535).to_u16())\n"
            "            state >>= 16\n"
            "        }\n"
            "        state = ((state / sym.freq) << scale_bits) + (state % sym.freq) + sym.cum\n"
            "    }\n"
            "    RansStream { state, words }\n"
            "}\n\n"
            "pub fn rans_decode(stream: RansStream, count: u64, table: [RansSym], scale_bits: u64) -> Vec<u8> {\n"
            "    let rans_l: u64 = 65536\n"
            "    let mask: u64 = (1 << scale_bits) - 1\n"
            "    let state = stream.state\n"
            "    let pos = stream.words.len()\n"
            "    let out: Vec<u8> = []\n"
            "    for _ in 0..count {\n"
            "        let slot = state & mask\n"
            "        let found: u64 = 0\n"
            "        for s in 0..table.len() {\n"
            "            let sym = table[s]\n"
            "            if sym.cum <= slot && slot < sym.cum + sym.freq {\n"
            "                found = s\n"
            "                break\n"
            "            }\n"
            "        }\n"
            "        let sym = table[found]\n"
            "        out.push(found.to_u8())\n"
            "        state = sym.freq * (state >> scale_bits) + slot - sym.cum\n"
            "        while state < rans_l && pos > 0 {\n"
            "            pos -= 1\n"
            "            state = (state << 16) | stream.words[pos].to_u64()\n"
            "        }\n"
            "    }\n"
            "    out\n"
            "}\n"
        ),
        negative_compile_cases=(
            'test "reject zero rans freq" { let _ = RansSym { freq: 0, cum: 0 } }',
        ),
        required_signatures=(
            "pub type PosFreq",
            "pub struct RansStream",
            "pub struct RansSym",
            "pub fn rans_encode(syms: [u8], table: [RansSym], scale_bits: u64) -> RansStream",
            "pub fn rans_decode(stream: RansStream, count: u64, table: [RansSym], scale_bits: u64) -> Vec<u8>",
        ),
        tags=("eval", "pseudocode", "compression", "ans", "where"),
    ),
)

ALGO_TRAIN_TASKS: tuple[Task, ...] = (
    # ------------------------------------------------------------------
    # TRAIN SPLIT — 6 disjoint deep-cut algorithms (incl. MTF+Delta, LZ77)
    # ------------------------------------------------------------------
    Task(
        id="train-algo-egcd",
        split=Split.TRAIN,
        family=TaskFamily.ALGO_PSEUDOCODE,
        title="Extended Euclidean Algorithm and Bezout coefficients",
        provenance="Pseudocode-to-Blood disjoint train task: Extended GCD",
        prompt=(
            "Implement the iterative Extended Euclidean Algorithm from this specification:\n"
            "- `@derive(Copy, std.Eq) pub struct Bezout { pub g: i64, pub x: i64, pub y: i64 }`.\n"
            "- Start with `(old_r, r) = (a, b)`, `(old_s, s) = (1, 0)`, `(old_t, t) = (0, 1)`.\n"
            "- While `r != 0`: compute `q = old_r / r`, then simultaneously update "
            "`(old_r, r) = (r, old_r - q * r)`, `(old_s, s) = (s, old_s - q * s)`, `(old_t, t) = (t, old_t - q * t)`.\n"
            "- If `old_r < 0`, negate `old_r`, `old_s`, and `old_t` so `g >= 0` and `a*x + b*y == g`."
        ),
        signature_hint=(
            "namespace bench_task\n"
            "@derive(std.Eq, Copy)\n"
            "pub struct Bezout { pub g: i64, pub x: i64, pub y: i64 }\n"
            "pub fn egcd(a: i64, b: i64) -> Bezout"
        ),
        test_harness=(
            'test "egcd bezout identity" {\n'
            "    let r1 = egcd(240, 46)\n"
            "    assert r1.g == 2\n"
            "    assert 240 * r1.x + 46 * r1.y == r1.g\n"
            "    let r2 = egcd(-30, 18)\n"
            "    assert r2.g == 6\n"
            "    assert (-30) * r2.x + 18 * r2.y == r2.g\n"
            "    let r3 = egcd(17, 0)\n"
            "    assert r3 == Bezout { g: 17, x: 1, y: 0 }\n"
            "}\n"
        ),
        reference_solution=(
            "namespace bench_task\n\n"
            "@derive(Copy, std.Eq)\n"
            "pub struct Bezout { pub g: i64, pub x: i64, pub y: i64 }\n\n"
            "pub fn egcd(a: i64, b: i64) -> Bezout {\n"
            "    let old_r = a\n"
            "    let r = b\n"
            "    let old_s: i64 = 1\n"
            "    let s: i64 = 0\n"
            "    let old_t: i64 = 0\n"
            "    let t: i64 = 1\n"
            "    while r != 0 {\n"
            "        let q = old_r / r\n"
            "        let nr = old_r - q * r\n"
            "        old_r = r\n"
            "        r = nr\n"
            "        let ns = old_s - q * s\n"
            "        old_s = s\n"
            "        s = ns\n"
            "        let nt = old_t - q * t\n"
            "        old_t = t\n"
            "        t = nt\n"
            "    }\n"
            "    if old_r < 0 {\n"
            "        Bezout { g: -old_r, x: -old_s, y: -old_t }\n"
            "    } else {\n"
            "        Bezout { g: old_r, x: old_s, y: old_t }\n"
            "    }\n"
            "}\n"
        ),
        tags=("train", "pseudocode", "number-theory"),
    ),
    Task(
        id="train-algo-levenshtein",
        split=Split.TRAIN,
        family=TaskFamily.ALGO_PSEUDOCODE,
        title="Two-row Levenshtein edit distance over bytes",
        provenance="Pseudocode-to-Blood disjoint train task: Wagner-Fischer DP",
        prompt=(
            "Code two-row Wagner-Fischer Levenshtein distance over `[u8]` slices:\n"
            "- Initialize `prev = [0, 1, ..., |b|]` and `curr` of length `|b| + 1`.\n"
            "- For `i` from `1` to `|a|`: set `curr[0] = i`. For `j` from `1` to `|b|`: "
            "`cost = 0` if `a[i - 1] == b[j - 1]` else `1`; "
            "`curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)`. Copy `curr` into `prev`.\n"
            "- Return `prev[|b|]`."
        ),
        signature_hint=(
            "namespace bench_task\n"
            "pub fn edit_distance(a: [u8], b: [u8]) -> u64"
        ),
        test_harness=(
            'test "levenshtein byte distance" {\n'
            "    // kitten -> sitting = 3\n"
            "    let k: Vec<u8> = [107, 105, 116, 116, 101, 110]\n"
            "    let s: Vec<u8> = [115, 105, 116, 116, 105, 110, 103]\n"
            "    assert edit_distance(k, s) == 3\n"
            "    assert edit_distance(k, k) == 0\n"
            "    let empty: Vec<u8> = []\n"
            "    assert edit_distance(empty, s) == 7\n"
            "}\n"
        ),
        reference_solution=(
            "namespace bench_task\n\n"
            "pub fn edit_distance(a: [u8], b: [u8]) -> u64 {\n"
            "    let m = a.len()\n"
            "    let n = b.len()\n"
            "    let prev: Vec<u64> = []\n"
            "    let curr: Vec<u64> = []\n"
            "    for j in 0..(n + 1) {\n"
            "        prev.push(j)\n"
            "        curr.push(0)\n"
            "    }\n"
            "    for i in 1..(m + 1) {\n"
            "        curr[0] = i\n"
            "        for j in 1..(n + 1) {\n"
            "            let cost: u64 = if a[i - 1] == b[j - 1] { 0 } else { 1 }\n"
            "            let del = prev[j] + 1\n"
            "            let ins = curr[j - 1] + 1\n"
            "            let sub = prev[j - 1] + cost\n"
            "            let best = if del < ins { del } else { ins }\n"
            "            curr[j] = if sub < best { sub } else { best }\n"
            "        }\n"
            "        for j in 0..(n + 1) {\n"
            "            prev[j] = curr[j]\n"
            "        }\n"
            "    }\n"
            "    prev[n]\n"
            "}\n"
        ),
        tags=("train", "pseudocode", "dp"),
    ),
    Task(
        id="train-algo-bmh",
        split=Split.TRAIN,
        family=TaskFamily.ALGO_PSEUDOCODE,
        title="Boyer-Moore-Horspool first-match search",
        provenance="Pseudocode-to-Blood disjoint train task: Horspool (1980)",
        prompt=(
            "Implement Boyer-Moore-Horspool first-match byte search:\n"
            "- If `needle` is empty, return `.Some(0)`. If `|needle| > |haystack|`, return `.None`.\n"
            "- Build a 256-entry `skip` table initialized to `|needle|`. "
            "For `k` in `0..(|needle| - 1)`, set `skip[needle[k].to_u64()] = |needle| - 1 - k`.\n"
            "- Set `pos = 0`. While `pos + |needle| <= |haystack|`: compare backward from `j = |needle| - 1` down to `0`. "
            "If all match, return `.Some(pos)`. Otherwise advance `pos += skip[haystack[pos + |needle| - 1].to_u64()]`. "
            "Return `.None` if no match occurs."
        ),
        signature_hint=(
            "namespace bench_task\n"
            "pub fn bmh_find_first(haystack: [u8], needle: [u8]) -> Option<u64>"
        ),
        test_harness=(
            'test "bmh first match" {\n'
            "    let hay: Vec<u8> = [104, 101, 108, 108, 111, 32, 119, 111, 114, 108, 100]\n"
            "    let ndl: Vec<u8> = [119, 111, 114, 108, 100]\n"
            "    assert bmh_find_first(hay, ndl) == .Some(6)\n"
            "    let miss: Vec<u8> = [120, 121, 122]\n"
            "    assert bmh_find_first(hay, miss) == .None\n"
            "    let empty: Vec<u8> = []\n"
            "    assert bmh_find_first(hay, empty) == .Some(0)\n"
            "}\n"
        ),
        reference_solution=(
            "namespace bench_task\n\n"
            "pub fn bmh_find_first(haystack: [u8], needle: [u8]) -> Option<u64> {\n"
            "    let m = needle.len()\n"
            "    let n = haystack.len()\n"
            "    if m == 0 { return .Some(0) }\n"
            "    if m > n { return .None }\n"
            "    let skip: Vec<u64> = []\n"
            "    for _ in 0..256 { skip.push(m) }\n"
            "    for k in 0..(m - 1) {\n"
            "        skip[needle[k].to_u64()] = m - 1 - k\n"
            "    }\n"
            "    let pos: u64 = 0\n"
            "    while pos + m <= n {\n"
            "        let matched = true\n"
            "        let j = m\n"
            "        while j > 0 {\n"
            "            j -= 1\n"
            "            if haystack[pos + j] != needle[j] {\n"
            "                matched = false\n"
            "                break\n"
            "            }\n"
            "        }\n"
            "        if matched { return .Some(pos) }\n"
            "        pos += skip[haystack[pos + m - 1].to_u64()]\n"
            "    }\n"
            "    .None\n"
            "}\n"
        ),
        tags=("train", "pseudocode", "string"),
    ),
    Task(
        id="train-algo-floyd-warshall",
        split=Split.TRAIN,
        family=TaskFamily.ALGO_PSEUDOCODE,
        title="Floyd-Warshall all-pairs shortest paths",
        provenance="Pseudocode-to-Blood disjoint train task: Floyd-Warshall",
        prompt=(
            "Implement Floyd-Warshall shortest paths over a flat `n * n` matrix of `Option<i64>`:\n"
            "- `@derive(Copy, std.Eq) pub struct WeightedArc { pub u: u64, pub v: u64, pub w: i64 }`.\n"
            "- Initialize `dist` of length `n * n` to `.None`, set diagonal `dist[i * n + i] = .Some(0)`, "
            "and for each valid arc `(u, v, w)` keep the minimum weight in `dist[u * n + v]`.\n"
            "- Triple loop `k`, `i`, `j` over `0..n`: if both `dist[i * n + k]` is `.Some(a)` and `dist[k * n + j]` is `.Some(b)`, "
            "relax `dist[i * n + j]` with `a + b` when absent or strictly smaller.\n"
            "- If any diagonal `dist[i * n + i]` is `< 0`, return `.None` (negative cycle); otherwise return `.Some(dist)`."
        ),
        signature_hint=(
            "namespace bench_task\n"
            "@derive(std.Eq, Copy)\n"
            "pub struct WeightedArc { pub u: u64, pub v: u64, pub w: i64 }\n"
            "pub fn floyd_warshall(n: u64, arcs: [WeightedArc]) -> Option<Vec<Option<i64>>>"
        ),
        test_harness=(
            'test "floyd warshall paths and negative cycle" {\n'
            "    let arcs: Vec<WeightedArc> = [\n"
            "        WeightedArc { u: 0, v: 1, w: 4 },\n"
            "        WeightedArc { u: 0, v: 2, w: 11 },\n"
            "        WeightedArc { u: 1, v: 2, w: 2 },\n"
            "        WeightedArc { u: 2, v: 0, w: 3 },\n"
            "    ]\n"
            "    if floyd_warshall(3, arcs) is .Some(d) {\n"
            "        assert d[0 * 3 + 2] == .Some(6)\n"
            "        assert d[2 * 3 + 1] == .Some(7)\n"
            "    } else {\n"
            "        assert false\n"
            "    }\n"
            "    let neg: Vec<WeightedArc> = [\n"
            "        WeightedArc { u: 0, v: 1, w: 1 },\n"
            "        WeightedArc { u: 1, v: 0, w: -3 },\n"
            "    ]\n"
            "    assert floyd_warshall(2, neg) == .None\n"
            "}\n"
        ),
        reference_solution=(
            "namespace bench_task\n\n"
            "@derive(Copy, std.Eq)\n"
            "pub struct WeightedArc { pub u: u64, pub v: u64, pub w: i64 }\n\n"
            "pub fn floyd_warshall(n: u64, arcs: [WeightedArc]) -> Option<Vec<Option<i64>>> {\n"
            "    let dist: Vec<Option<i64>> = []\n"
            "    for _ in 0..(n * n) { dist.push(.None) }\n"
            "    for i in 0..n { dist[i * n + i] = .Some(0) }\n"
            "    for arc in arcs {\n"
            "        if arc.u < n && arc.v < n {\n"
            "            let idx = arc.u * n + arc.v\n"
            "            if dist[idx] is .Some(cur) {\n"
            "                if arc.w < cur { dist[idx] = .Some(arc.w) }\n"
            "            } else {\n"
            "                dist[idx] = .Some(arc.w)\n"
            "            }\n"
            "        }\n"
            "    }\n"
            "    for k in 0..n {\n"
            "        for i in 0..n {\n"
            "            if dist[i * n + k] is .Some(dik) {\n"
            "                for j in 0..n {\n"
            "                    if dist[k * n + j] is .Some(dkj) {\n"
            "                        let cand = dik + dkj\n"
            "                        let ij = i * n + j\n"
            "                        if dist[ij] is .Some(cur) {\n"
            "                            if cand < cur { dist[ij] = .Some(cand) }\n"
            "                        } else {\n"
            "                            dist[ij] = .Some(cand)\n"
            "                        }\n"
            "                    }\n"
            "                }\n"
            "            }\n"
            "        }\n"
            "    }\n"
            "    for i in 0..n {\n"
            "        if dist[i * n + i] is .Some(dii) && dii < 0 {\n"
            "            return .None\n"
            "        }\n"
            "    }\n"
            "    .Some(dist)\n"
            "}\n"
        ),
        tags=("train", "pseudocode", "graph"),
    ),
    Task(
        id="train-algo-mtf-delta",
        split=Split.TRAIN,
        family=TaskFamily.ALGO_PSEUDOCODE,
        title="Move-to-Front byte transform and signed delta codec",
        provenance="Pseudocode-to-Blood disjoint train compression task: MTF + Delta",
        prompt=(
            "Implement Move-to-Front (MTF) byte coding and signed integer delta coding:\n"
            "- `mtf_encode(raw)`: initialize `alphabet = [0u8, 1u8, ..., 255u8]`. For each byte `b` in `raw`, "
            "find its index `pos` in `alphabet`, emit `pos.to_u8()`, and shift `alphabet[0..pos]` right by 1, placing `b` at `alphabet[0]`.\n"
            "- `mtf_decode(codes)`: start with the same `0..255` alphabet; for each `pos` in `codes`, "
            "read `b = alphabet[pos.to_u64()]`, emit `b`, and move `b` to index `0`.\n"
            "- `delta_encode(vals)` / `delta_decode(diffs)`: store `vals[0]` verbatim and each subsequent element as `vals[i] - vals[i - 1]` (and invert by prefix sums)."
        ),
        signature_hint=(
            "namespace bench_task\n"
            "pub fn mtf_encode(raw: [u8]) -> Vec<u8>\n"
            "pub fn mtf_decode(codes: [u8]) -> Vec<u8>\n"
            "pub fn delta_encode(vals: [i64]) -> Vec<i64>\n"
            "pub fn delta_decode(diffs: [i64]) -> Vec<i64>"
        ),
        test_harness=(
            'test "mtf and delta round-trip" {\n'
            "    let raw: Vec<u8> = [97, 97, 97, 98, 98, 97, 99, 99]\n"
            "    let codes = mtf_encode(raw)\n"
            "    assert codes[0] == 97 && codes[1] == 0 && codes[2] == 0\n"
            "    assert mtf_decode(codes) == raw\n"
            "    let seq: Vec<i64> = [100, 102, 102, 99, 105]\n"
            "    let diffs = delta_encode(seq)\n"
            "    let want_d: Vec<i64> = [100, 2, 0, -3, 6]\n"
            "    assert diffs == want_d\n"
            "    assert delta_decode(diffs) == seq\n"
            "}\n"
        ),
        reference_solution=(
            "namespace bench_task\n\n"
            "priv fn init_alphabet() -> Vec<u8> {\n"
            "    let alpha: Vec<u8> = []\n"
            "    for i in 0..256 { alpha.push(i.to_u8()) }\n"
            "    alpha\n"
            "}\n\n"
            "pub fn mtf_encode(raw: [u8]) -> Vec<u8> {\n"
            "    let alpha = init_alphabet()\n"
            "    let out: Vec<u8> = []\n"
            "    for b in raw {\n"
            "        let pos: u64 = 0\n"
            "        for i in 0..256 {\n"
            "            if alpha[i] == b {\n"
            "                pos = i\n"
            "                break\n"
            "            }\n"
            "        }\n"
            "        out.push(pos.to_u8())\n"
            "        let j = pos\n"
            "        while j > 0 {\n"
            "            alpha[j] = alpha[j - 1]\n"
            "            j -= 1\n"
            "        }\n"
            "        alpha[0] = b\n"
            "    }\n"
            "    out\n"
            "}\n\n"
            "pub fn mtf_decode(codes: [u8]) -> Vec<u8> {\n"
            "    let alpha = init_alphabet()\n"
            "    let out: Vec<u8> = []\n"
            "    for c in codes {\n"
            "        let pos = c.to_u64()\n"
            "        let b = alpha[pos]\n"
            "        out.push(b)\n"
            "        let j = pos\n"
            "        while j > 0 {\n"
            "            alpha[j] = alpha[j - 1]\n"
            "            j -= 1\n"
            "        }\n"
            "        alpha[0] = b\n"
            "    }\n"
            "    out\n"
            "}\n\n"
            "pub fn delta_encode(vals: [i64]) -> Vec<i64> {\n"
            "    let out: Vec<i64> = []\n"
            "    if vals.is_empty() { return out }\n"
            "    out.push(vals[0])\n"
            "    for i in 1..vals.len() {\n"
            "        out.push(vals[i] - vals[i - 1])\n"
            "    }\n"
            "    out\n"
            "}\n\n"
            "pub fn delta_decode(diffs: [i64]) -> Vec<i64> {\n"
            "    let out: Vec<i64> = []\n"
            "    if diffs.is_empty() { return out }\n"
            "    let acc = diffs[0]\n"
            "    out.push(acc)\n"
            "    for i in 1..diffs.len() {\n"
            "        acc += diffs[i]\n"
            "        out.push(acc)\n"
            "    }\n"
            "    out\n"
            "}\n"
        ),
        tags=("train", "pseudocode", "compression", "mtf"),
    ),
    Task(
        id="train-algo-lz77",
        split=Split.TRAIN,
        family=TaskFamily.ALGO_PSEUDOCODE,
        title="LZ77 sliding-window tokenizer and decoder",
        provenance="Pseudocode-to-Blood disjoint train compression task: Ziv & Lempel (1977)",
        prompt=(
            "Implement greedy LZ77 sliding-window compression and decompression:\n"
            "- `@derive(Copy, std.Eq) pub struct LzTok { pub dist: u64, pub length: u64, pub lit: Option<u8> }`.\n"
            "- `lz77_encode(src, win_size)`: set `pos = 0`. While `pos < |src|`: search starting positions "
            "`start` in `max(0, pos - win_size)..pos` for the longest match `mlen` (allowing overlapping copies where `src[start + k] == src[pos + k]`). "
            "Emit `LzTok { dist: best_dist, length: best_len, lit }` where `lit` is `.Some(src[pos + best_len])` if `pos + best_len < |src|` else `.None`, "
            "and advance `pos += best_len + (1 if lit is .Some else 0)`.\n"
            "- `lz77_decode(tokens)`: for each token, copy `length` bytes one at a time from `out[out.len() - dist]` (handling overlapping RLE copies), "
            "then push `b` if `lit is .Some(b)`."
        ),
        signature_hint=(
            "namespace bench_task\n"
            "@derive(std.Eq, Copy)\n"
            "pub struct LzTok { pub dist: u64, pub length: u64, pub lit: Option<u8> }\n"
            "pub fn lz77_encode(src: [u8], win_size: u64) -> Vec<LzTok>\n"
            "pub fn lz77_decode(tokens: [LzTok]) -> Vec<u8>"
        ),
        test_harness=(
            'test "lz77 encode decode round-trip" {\n'
            "    // \"abababab\" exercises overlapping copy\n"
            "    let s1: Vec<u8> = [97, 98, 97, 98, 97, 98, 97, 98]\n"
            "    let toks1 = lz77_encode(s1, 16)\n"
            "    assert toks1.len() < s1.len()\n"
            "    assert lz77_decode(toks1) == s1\n"
            "    let s2: Vec<u8> = [65, 66, 67, 65, 66, 67, 68, 65, 66, 67, 68]\n"
            "    assert lz77_decode(lz77_encode(s2, 8)) == s2\n"
            "    let empty: Vec<u8> = []\n"
            "    assert lz77_decode(lz77_encode(empty, 8)).is_empty()\n"
            "}\n"
        ),
        reference_solution=(
            "namespace bench_task\n\n"
            "@derive(Copy, std.Eq)\n"
            "pub struct LzTok { pub dist: u64, pub length: u64, pub lit: Option<u8> }\n\n"
            "pub fn lz77_encode(src: [u8], win_size: u64) -> Vec<LzTok> {\n"
            "    let out: Vec<LzTok> = []\n"
            "    let n = src.len()\n"
            "    let pos: u64 = 0\n"
            "    while pos < n {\n"
            "        let win_start: u64 = if pos > win_size { pos - win_size } else { 0 }\n"
            "        let best_dist: u64 = 0\n"
            "        let best_len: u64 = 0\n"
            "        for start in win_start..pos {\n"
            "            let k: u64 = 0\n"
            "            while pos + k < n && src[start + k] == src[pos + k] {\n"
            "                k += 1\n"
            "            }\n"
            "            if k > best_len {\n"
            "                best_len = k\n"
            "                best_dist = pos - start\n"
            "            }\n"
            "        }\n"
            "        if pos + best_len < n {\n"
            "            out.push(LzTok { dist: best_dist, length: best_len, lit: .Some(src[pos + best_len]) })\n"
            "            pos += best_len + 1\n"
            "        } else {\n"
            "            out.push(LzTok { dist: best_dist, length: best_len, lit: .None })\n"
            "            pos += best_len\n"
            "        }\n"
            "    }\n"
            "    out\n"
            "}\n\n"
            "pub fn lz77_decode(tokens: [LzTok]) -> Vec<u8> {\n"
            "    let out: Vec<u8> = []\n"
            "    for tok in tokens {\n"
            "        for _ in 0..tok.length {\n"
            "            let idx = out.len() - tok.dist\n"
            "            out.push(out[idx])\n"
            "        }\n"
            "        if tok.lit is .Some(b) {\n"
            "            out.push(b)\n"
            "        }\n"
            "    }\n"
            "    out\n"
            "}\n"
        ),
        tags=("train", "pseudocode", "compression", "lz77"),
    ),
)
