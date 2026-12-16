"""Species-resolved coverage distances for sparse per-atom histograms."""

import math

import numpy as np


def top_k_mean(values, k):
    """Average the largest min(k, N) values in a nonempty array."""
    first = max(0, len(values) - k)
    return float(np.mean(np.partition(values, first)[first:]))


class EnvironmentBank:
    """Deduplicate reference histograms by central element and exact values.

    The nearest Euclidean distance d is mapped to d / sqrt(1 + d²).
    An unrepresented central species has maximal distance 1.
    """

    def __init__(self, environments=()):
        self._by_element = {}
        self.add(environments)

    @property
    def environments(self):
        return ((element, histogram) for element, group in self._by_element.items()
                for histogram in group.values())

    def add(self, environments):
        for element, histogram in environments:
            key = tuple(sorted((channel, value) for channel, value in histogram.items() if value))
            self._by_element.setdefault(element, {}).setdefault(key, histogram)

    def nearest(self, environments):
        """Return per-atom distances to the pooled reference environments."""
        nearest = []
        cache = {}
        for element, histogram in environments:
            key = (element, tuple(sorted((channel, value) for channel, value in histogram.items() if value)))
            if key not in cache:
                group = self._by_element.get(element, {})
                squared = min((sum((histogram.get(k, 0.0) - ref.get(k, 0.0))**2
                                   for k in histogram.keys() | ref.keys())
                               for ref in group.values()), default=math.inf)
                cache[key] = math.sqrt(squared / (1 + squared)) if math.isfinite(squared) else 1.0
            nearest.append(cache[key])
        return np.asarray(nearest)
