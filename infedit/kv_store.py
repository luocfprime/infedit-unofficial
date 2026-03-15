class ContextStore:
    def __init__(self):
        """
        A class to store cross context information.
        """
        self.ctx = {}  # key: attention processor path, value: a context dict

    def is_empty(self):
        return len(self.ctx) == 0

    def clear(self):
        self.ctx = {}
