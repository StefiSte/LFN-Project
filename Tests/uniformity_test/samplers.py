"""Edge-swap samplers for random directed graphs (null models A and B).

Model A: random directed graphs where every node keeps its in- and out-degree.
Model B: as A, and in addition every node keeps its number of mutual pairs
         (u->v and v->u) and its numbers of one-way in/out links.

Both are Markov chains like RandomGraphFixedDegrees seen in class:
at each step we propose a random move; if the move would break the graph
(self-loop, duplicate edge, ...) we REJECT it and the graph stays the same.
Counting rejected moves as "stay" steps keeps the chain symmetric, which is
what makes the stationary distribution uniform.

Graphs are on nodes 0..n-1 and are given as a list of directed edges (u, v).
"""
import random


class _EdgeList:
    """List of edges with O(1) random choice, membership test and replacement."""

    def __init__(self, edges):
        self.items = list(edges)
        self.pos = {e: i for i, e in enumerate(self.items)}

    def __len__(self):
        return len(self.items)

    def __contains__(self, e):
        return e in self.pos

    def random(self, rng):
        return self.items[rng.randrange(len(self.items))]

    def replace(self, old, new):
        i = self.pos.pop(old)
        self.items[i] = new
        self.pos[new] = i


class ModelA:
    """Directed graphs with fixed in- and out-degrees.

    Markov chain of Berger and Mueller-Hannemann ("Uniform Sampling of
    Undirected and Directed Graphs with a Fixed Degree Sequence",
    arXiv:0912.0685). At each step two distinct arcs (a,b), (c,d) are drawn
    uniformly at random:
      * if they form a directed path a->b->d and the arc d->a exists, the
        three arcs form a directed triangle: if it is induced (none of the
        reversed arcs b->a, d->b, a->d exists) it is reoriented to
        a->d->b->a, otherwise nothing happens;
      * otherwise we try the swap (a,b),(c,d) -> (a,d),(c,b); if it would
        create a self-loop or a duplicate arc, nothing happens.
    The paper proves that swaps + reorientations reach every graph with the
    same degrees, and that the chain converges to the uniform distribution.

    use_triangles=False : swaps only (shows why reorientations are needed)
    retry_invalid=True  : the "not correct" variant seen in class, which keeps
                          drawing new arcs until a move succeeds, instead of
                          staying
    """

    def __init__(self, edges, n, seed=0, use_triangles=True, retry_invalid=False):
        self.n = n
        self.E = _EdgeList(edges)
        self.rng = random.Random(seed)
        self.use_triangles = use_triangles
        self.retry_invalid = retry_invalid
        self.proposed = 0
        self.rejected = 0

    def _try_move(self):
        """One proposal of the chain. Returns False if the graph must stay."""
        E = self.E
        if len(E) < 2:
            return True
        i, j = self.rng.sample(range(len(E)), 2)
        (a, b), (c, d) = E.items[i], E.items[j]
        if b == c:                               # directed path a->b->d
            if not self.use_triangles or d == a or (d, a) not in E:
                return False
            if (b, a) in E or (d, b) in E or (a, d) in E:   # triangle not induced
                return False
            E.replace((a, b), (b, a))            # reorient a->b->d->a
            E.replace((b, d), (d, b))            # into     a->d->b->a
            E.replace((d, a), (a, d))
            return True
        if a == c or b == d:                     # the swap would not change anything
            return True
        if a == d:                               # self-loop
            return False
        if (a, d) in E or (c, b) in E:           # duplicate arc
            return False
        E.replace((a, b), (a, d))
        E.replace((c, d), (c, b))
        return True

    def step(self):
        self.proposed += 1
        ok = self._try_move()
        if self.retry_invalid:
            while not ok:                        # WRONG on purpose: never "stays"
                ok = self._try_move()
        if not ok:
            self.rejected += 1

    def run(self, steps):
        for _ in range(steps):
            self.step()

    def graph(self):
        return frozenset(self.E.items)


class ModelB:
    """Directed graphs with fixed mutual-pair degrees and one-way in/out degrees.

    The graph is split into
      M: undirected graph of mutual pairs {a,b} (a->b and b->a both present)
      O: directed graph of one-way links a->b (b->a absent)
    At each step, with probability 1/2 we try an undirected swap in M (the
    algorithm seen in class), and with probability 1/2 we try a move of
    ModelA (Berger and Mueller-Hannemann) in O. To merge the two graphs
    safely, a move is rejected if a new link would use a pair of nodes that
    is already linked in M or in O (in either direction): this way no pair is
    linked twice and no new mutual pair is created (the "merge rule").
    The probabilities 1/2, 1/2 do not affect uniformity, only the speed:
    any fixed probabilities keep the chain symmetric.
    """

    def __init__(self, edges, n, seed=0):
        edges = set(edges)
        mutual = {(min(u, v), max(u, v)) for (u, v) in edges if (v, u) in edges}
        oneway = [(u, v) for (u, v) in sorted(edges) if (v, u) not in edges]
        self.n = n
        self.M = _EdgeList(sorted(mutual))
        self.O = _EdgeList(oneway)
        self.rng = random.Random(seed)
        self.proposed = 0
        self.rejected = 0
        self.rejected_merge = 0      # rejections caused by the merge rule

    def _pair_used(self, a, b):
        return ((a, b) in self.O or (b, a) in self.O
                or (min(a, b), max(a, b)) in self.M)

    def _try_swap_M(self):
        rng, M = self.rng, self.M
        if len(M) < 2:
            return True
        i, j = rng.sample(range(len(M)), 2)
        (a, b), (c, d) = M.items[i], M.items[j]
        if rng.random() < 0.5:               # random orientation of undirected edges
            a, b = b, a
        if rng.random() < 0.5:
            c, d = d, c
        if a == c or b == d:                 # nothing changes
            return True
        if a == d or c == b:                 # self-loop
            return False
        n1, n2 = (min(a, d), max(a, d)), (min(c, b), max(c, b))
        if n1 in M or n2 in M:               # duplicate mutual pair
            return False
        if self._pair_used(a, d) or self._pair_used(c, b):
            self.rejected_merge += 1         # clash with a one-way link
            return False
        old_i, old_j = M.items[i], M.items[j]
        M.replace(old_i, n1)
        M.replace(old_j, n2)
        return True

    def _try_move_O(self):
        """A move of ModelA on the one-way graph O, plus the merge rule."""
        O = self.O
        if len(O) < 2:
            return True
        i, j = self.rng.sample(range(len(O)), 2)
        (a, b), (c, d) = O.items[i], O.items[j]
        if b == c:                               # directed path a->b->d in O
            if d == a or (d, a) not in O:
                return False
            # the three pairs are already used by one-way links, so the
            # reversed arcs are absent (the triangle is induced) and
            # reorienting it cannot clash with M or create mutual pairs
            O.replace((a, b), (b, a))
            O.replace((b, d), (d, b))
            O.replace((d, a), (a, d))
            return True
        if a == c or b == d:                     # nothing changes
            return True
        if a == d:                               # self-loop
            return False
        if (a, d) in O or (c, b) in O:           # duplicate arc
            return False
        if self._pair_used(a, d) or self._pair_used(c, b):
            self.rejected_merge += 1             # would create a mutual pair or overlap M
            return False
        O.replace((a, b), (a, d))
        O.replace((c, d), (c, b))
        return True

    def step(self):
        self.proposed += 1
        if self.rng.random() < 0.5:
            ok = self._try_swap_M()
        else:
            ok = self._try_move_O()
        if not ok:
            self.rejected += 1

    def run(self, steps):
        for _ in range(steps):
            self.step()

    def graph(self):
        edges = set(self.O.items)
        for a, b in self.M.items:
            edges.add((a, b))
            edges.add((b, a))
        return frozenset(edges)
