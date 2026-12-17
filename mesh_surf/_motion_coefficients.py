"""Small per-trial cache of limit-independent coefficient bounds."""

from collections import OrderedDict


class CoefficientCache:
    """Store scalar bounds only, including unsuccessful attempts."""

    def __init__(self, capacity):
        self.capacity = capacity
        self.clear()

    def clear(self):
        self.results = OrderedDict()
        self.hits = 0

    def record(self, key, result):
        if self.capacity:
            self.results[key] = result
            if len(self.results) > self.capacity:
                self.results.popitem(last=False)

    def find(self, key):
        if key not in self.results:
            return False, None
        self.hits += 1
        self.results.move_to_end(key)
        return True, self.results[key]
