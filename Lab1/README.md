# Implementação de Self-Attention (Lab P1-01)

Este repositório contém a implementação **from scratch (do zero)** do mecanismo de **Scaled Dot-Product Attention**, fundamental para arquiteturas Transformer.

## 📁 Estrutura do Projeto

* `attention.py` — Classe principal contendo a lógica matemática
* `test_attention.py` — Script para validação com dados de exemplo

## ▶️ Como Rodar

Certifique-se de ter **Python** e **NumPy** instalados.

### 1. Clone o repositório

```bash
git clone https://github.com/lucasrbsouza/processamento-de-linguagem-natural-icev.git
cd processamento-de-linguagem-natural-icev
cd Lab1
```

### 2. Instale as dependências (se necessário)

```bash
pip install numpy
```

### 3. Execute o teste

```bash
python test_attention.py
```

## 🧠 Explicação Teórica

A implementação segue estritamente a equação do **Scaled Dot-Product Attention**:

[
\text{Attention}(Q, K, V) =
\text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V
]

### 🔎 Fator de Normalização ((\sqrt{d_k}))

Dividimos o produto escalar (QK^T) pela raiz quadrada da dimensão das chaves ((d_k)).

#### Por que isso é necessário?

Quando a dimensão (d_k) é grande, o produto escalar pode assumir valores muito altos (positivos ou negativos). Isso empurra a função **softmax** para regiões onde os gradientes são extremamente pequenos (*vanishing gradients*), dificultando o treinamento.

A normalização mantém a variância sob controle e estabiliza o processo de aprendizado.

## 📊 Exemplo de Input/Output

### Input (Q)

```python
[[1, 0, 1, 0],
 [0, 2, 0, 2]]
```

### Output Esperado (aproximado)

Uma matriz onde cada linha é uma soma ponderada dos vetores de valor (**V**), baseada na similaridade entre **Q** e **K**:

```python
[[15.2, 25.2],  # Foca mis nos Values associados a Keys similares a Q1
 [48.1, 58.1]]  # Foca mais nos Values associados a Keys similres a Q2
```
