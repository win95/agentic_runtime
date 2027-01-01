"""Projection handlers — state reconciliation (design §5.4)."""


class UnrecoverableDriftError(RuntimeError):
    """L1 says an object is active but it is gone from Neo4j."""
