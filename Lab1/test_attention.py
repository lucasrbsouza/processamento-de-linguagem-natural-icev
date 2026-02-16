import numpy as np
from attention import SelfAttention

def run_test():
    print("--- Teste do Mecanismo de Self-Attention ---")

    attention_mech = SelfAttention()

    np.random.seed(42)
    
    Q = np.array([[1, 0, 1, 0],   # Query 1
                  [0, 2, 0, 2],   # Query 2
                  [1, 1, 1, 1]])  # Query 3
    
    K = np.array([[1, 0, 1, 0],   
                  [1, 0, 1, 0],   
                  [0, 2, 0, 2]])
                  
    V = np.array([[10, 20],       # Value 1
                  [30, 40],       # Value 2
                  [50, 60]])      # Value 3

    print(f"Shape Q: {Q.shape}")
    print(f"Shape K: {K.shape}")
    print(f"Shape V: {V.shape}")

    output, weights = attention_mech.forward(Q, K, V)

    print("\nMatriz de Pesos (Attention Weights - Softmax):")
    print(np.round(weights, 4))
    
    print("\nOutput Final (Weights * V):")
    print(output)

    expected_shape = (Q.shape[0], V.shape[1])
    assert output.shape == expected_shape, f"Erro: Shape esperado {expected_shape}, recebido {output.shape}"
    print("\n[SUCESSO] O teste rodou sem erros e as dimensões estão corretas.")

if __name__ == "__main__":
    run_test()