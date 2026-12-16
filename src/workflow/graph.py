"""Deterministic dependency ordering, independent of manifest node ordering."""


def topological_order(nodes):
    """Return a stable topological ordering or reject a cyclic graph."""
    pending = {node["id"]: set(node["depends_on"]) for node in nodes}
    order = []
    while pending:
        ready = [name for name, dependencies in pending.items() if not dependencies]
        if not ready:
            raise ValueError(f"Workflow dependency cycle: {sorted(pending)}")
        for name in ready:
            order.append(name)
            del pending[name]
        for dependencies in pending.values():
            dependencies.difference_update(ready)
    return order
