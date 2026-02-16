import numpy as np

class SelfAttention:
    """
    Implemetação do mecanismo de Scaled Dot-Product Attention
    baseado no paper 'Attention Is All You Need'.
    """

    def _softmax(self, x):
        e_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
        return e_x / np.sum(e_x, axis=-1, keepdims=True)

    def forward(self, query, key, value):
        d_k = key.shape[-1] 
        scores = np.dot(query, key.T)

        scaled_scores = scores / np.sqrt(d_k)

        attention_weights = self._softmax(scaled_scores)

        output = np.dot(attention_weights, value) 

        return output, attention_weights