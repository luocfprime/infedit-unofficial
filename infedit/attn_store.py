class UNetAttentionStore:
    def __init__(self):
        """
        A class to store attention maps for each attention layer.
        """
        self.attentions = {}  # key: path to attn module, value: attention map

    def clear(self):
        self.attentions = {}
