"""MAN triad labels in igraph's census order."""

TRIAD_LABELS = (
    "003",  # Three isolated nodes.
    "012",  # One directed edge and an isolated node.
    "102",  # One mutual pair and an isolated node.
    "021D",  # Two edges from one node to the other two.
    "021U",  # Two edges from two nodes to the same node.
    "021C",  # Directed path of two edges.
    "111D",  # Mutual pair with an edge into the pair from the third node.
    "111U",  # Mutual pair with an edge from the pair to the third node.
    "030T",  # Transitive tournament: A->B, B->C, A->C.
    "030C",  # Directed 3-cycle: A->B->C->A.
    "201",  # Two mutual pairs sharing a node.
    "120D",  # Mutual pair with two edges from the third node into the pair.
    "120U",  # Mutual pair with two edges from the pair to the third node.
    "120C",  # Mutual pair and two edges forming a directed cycle.
    "210",  # Two mutual pairs and one additional directed edge.
    "300",  # Three mutual pairs.
)

CONNECTED_TRIADS = TRIAD_LABELS[3:]
