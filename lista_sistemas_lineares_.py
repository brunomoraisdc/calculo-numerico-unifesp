# -*- coding: utf-8 -*-
"""
Cálculo Numérico - Lista de Exercícios
Sistemas lineares e implementação numérica

Este arquivo reúne a resolução manual (em comentários), o código em Python,
os resultados e as interpretações de todos os exercícios.

Para executar:  python lista_sistemas_lineares.py
Requisito: numpy
"""

import numpy as np


# =============================================================================
# PARTE 1 - CONCEITOS E RESOLUÇÃO MANUAL
# =============================================================================

# -----------------------------------------------------------------------------
# EXERCÍCIO 1 - Sistemas na forma matricial Ax = b
# -----------------------------------------------------------------------------
#
# a)  2x +  y = 7
#      x - 3y = -5
#
#     A = [[ 2,  1],      x = [x, y]^T      b = [ 7, -5]^T
#          [ 1, -3]]
#
# b)   x + 2y -  z = 2
#     3x -  y + 2z = 9
#     2x +  y +  z = 7
#
#     A = [[1,  2, -1],   x = [x, y, z]^T   b = [2, 9, 7]^T
#          [3, -1,  2],
#          [2,  1,  1]]

# -----------------------------------------------------------------------------
# EXERCÍCIO 2 - Eliminação de Gauss (resolução manual)
# -----------------------------------------------------------------------------
#
#     2x +  y -  z =   8
#    -3x -  y + 2z = -11
#    -2x +  y + 2z =  -3
#
# Matriz aumentada inicial:
#
#     [  2   1  -1 |   8 ]
#     [ -3  -1   2 | -11 ]
#     [ -2   1   2 |  -3 ]
#
# Etapa 1: eliminar a coluna 1 (pivô = 2).
#     Multiplicadores: m21 = -3/2 = -1,5  e  m31 = -2/2 = -1
#     L2 <- L2 + 1,5*L1
#     L3 <- L3 + 1*L1
#
#     [ 2   1    -1  |  8 ]
#     [ 0  0,5  0,5  |  1 ]
#     [ 0   2    1   |  5 ]
#
# Etapa 2: eliminar a coluna 2 (pivô = 0,5).
#     Multiplicador: m32 = 2/0,5 = 4
#     L3 <- L3 - 4*L2
#
#     [ 2   1    -1  |  8 ]
#     [ 0  0,5  0,5  |  1 ]
#     [ 0   0   -1   |  1 ]
#
# Substituição regressiva:
#     -z = 1                    =>  z = -1
#     0,5y + 0,5(-1) = 1        =>  y = 3
#     2x + 3 - (-1) = 8         =>  x = 2
#
# SOLUÇÃO: (x, y, z) = (2, 3, -1)
# Verificação (3ª equação): -2(2) + 3 + 2(-1) = -3  OK


# =============================================================================
# PARTE 2 - PROPRIEDADES E INTERPRETAÇÃO
# =============================================================================

# -----------------------------------------------------------------------------
# EXERCÍCIO 3 - Número de soluções
# -----------------------------------------------------------------------------
#
# a)  x + y = 3
#     2x + 2y = 6
#     [1 1 | 3]  --(L2 <- L2 - 2*L1)-->  [1 1 | 3]
#     [2 2 | 6]                          [0 0 | 0]
#     Linha nula => uma variável livre.
#     INFINITAS SOLUÇÕES: x = 3 - t, y = t, com t real.
#
# b)  x + y = 3
#     2x + 2y = 7
#     [1 1 | 3]  --(L2 <- L2 - 2*L1)-->  [1 1 | 3]
#     [2 2 | 7]                          [0 0 | 1]
#     A última linha diz 0 = 1 (contradição).
#     NENHUMA SOLUÇÃO (sistema incompatível).
#
# c)  x + y = 3
#     2x - y = 0
#     [1  1 | 3]  --(L2 <- L2 - 2*L1)-->  [1  1 |  3]
#     [2 -1 | 0]                          [0 -3 | -6]
#     -3y = -6 => y = 2;  x + 2 = 3 => x = 1.
#     SOLUÇÃO ÚNICA: (x, y) = (1, 2).
#
# Resumo: com n incógnitas, posto(A) = posto([A|b]) = n  -> solução única;
#         posto(A) = posto([A|b]) < n -> infinitas;
#         posto(A) < posto([A|b])     -> nenhuma.


def classificar_sistema(A, b):
    """Classifica um sistema pelo posto (complemento numérico do Ex. 3)."""
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float).reshape(-1, 1)
    n = A.shape[1]
    posto_A = np.linalg.matrix_rank(A)
    posto_Ab = np.linalg.matrix_rank(np.hstack([A, b]))
    if posto_A < posto_Ab:
        return "nenhuma solução"
    if posto_A == n:
        return "solução única"
    return "infinitas soluções"


# =============================================================================
# PARTE 3 - IMPLEMENTAÇÃO NUMÉRICA EM PYTHON
# =============================================================================

# -----------------------------------------------------------------------------
# EXERCÍCIO 4 - Eliminação de Gauss sem pivoteamento
# -----------------------------------------------------------------------------

def gauss_sem_pivoteamento(A, b, verbose=True):
    """
    Resolve Ax = b por eliminação de Gauss SEM pivoteamento.

    Parâmetros
    ----------
    A : matriz n x n dos coeficientes
    b : vetor independente de tamanho n
    verbose : se True, imprime a matriz aumentada a cada etapa

    Retorna
    -------
    x : vetor solução (numpy array)
    """
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float)
    n = len(b)

    # 1) Forma a matriz aumentada [A | b]
    M = np.hstack([A, b.reshape(-1, 1)])
    if verbose:
        print("Matriz aumentada inicial:\n", M, "\n")

    # 2) Eliminação: zera os elementos abaixo de cada pivô
    for k in range(n - 1):
        if abs(M[k, k]) < 1e-12:
            raise ZeroDivisionError(
                f"Pivô nulo na posição ({k},{k}); é necessário pivoteamento."
            )
        for i in range(k + 1, n):
            m = M[i, k] / M[k, k]            # multiplicador
            M[i, k:] = M[i, k:] - m * M[k, k:]
        if verbose:
            print(f"Após a etapa {k + 1}:\n", M, "\n")

    if abs(M[n - 1, n - 1]) < 1e-12:
        raise ZeroDivisionError("Último pivô nulo: sistema singular.")

    # 3) Substituição regressiva
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (M[i, -1] - M[i, i + 1:n] @ x[i + 1:n]) / M[i, i]
    return x


def exercicio_4():
    print("=" * 70)
    print("EXERCÍCIO 4 - Gauss sem pivoteamento (sistema do exercício 2)")
    print("=" * 70)
    A = [[2, 1, -1],
         [-3, -1, 2],
         [-2, 1, 2]]
    b = [8, -11, -3]

    x_gauss = gauss_sem_pivoteamento(A, b)
    x_numpy = np.linalg.solve(A, b)

    print("Solução (Gauss):           ", x_gauss)
    print("Solução (np.linalg.solve): ", x_numpy)
    print("Diferença máxima:          ", np.max(np.abs(x_gauss - x_numpy)))
    print()
    # INTERPRETAÇÃO:
    # O algoritmo reproduz a solução manual (2, 3, -1) e concorda com
    # numpy.linalg.solve, que usa fatoração LU com pivoteamento parcial.
    # Aqui os pivôs (2, 0,5 e -1) são não nulos, então o método sem
    # pivoteamento funciona. Em geral ele pode falhar ou perder precisão se
    # algum pivô for nulo ou muito pequeno; por isso, na prática, usa-se
    # pivoteamento.


# =============================================================================
# PARTE 4 - APLICAÇÃO
# =============================================================================

# -----------------------------------------------------------------------------
# EXERCÍCIO 5 - Modelo de balanço térmico
# -----------------------------------------------------------------------------
#
# a) Resolução manual
#
#     4T1 -  T2        = 15
#     -T1 + 4T2 -  T3  = 10
#          -  T2 + 3T3 = 10
#
#     [  4  -1   0 | 15 ]
#     [ -1   4  -1 | 10 ]
#     [  0  -1   3 | 10 ]
#
# Etapa 1: L2 <- L2 + (1/4)*L1
#
#     [ 4   -1     0 |  15    ]
#     [ 0  3,75   -1 |  13,75 ]
#     [ 0   -1     3 |  10    ]
#
# Etapa 2: L3 <- L3 + (1/3,75)*L2   (1/3,75 = 4/15)
#
#     [ 4   -1     0     |  15      ]
#     [ 0  3,75   -1     |  13,75   ]
#     [ 0   0    2,7333  |  13,6667 ]
#
# Substituição regressiva:
#     T3 = 13,6667 / 2,7333 = 5
#     3,75*T2 - 5 = 13,75   =>  T2 = 5
#     4*T1 - 5 = 15         =>  T1 = 5
#
# SOLUÇÃO: T1 = T2 = T3 = 5
# Verificação: -5 + 4(5) - 5 = 10 OK ;  -5 + 3(5) = 10 OK


def exercicio_5():
    print("=" * 70)
    print("EXERCÍCIO 5 - Balanço térmico")
    print("=" * 70)
    A = np.array([[4, -1, 0],
                  [-1, 4, -1],
                  [0, -1, 3]], dtype=float)
    b = np.array([15, 10, 10], dtype=float)

    T = gauss_sem_pivoteamento(A, b)
    print("Temperaturas (Gauss): ", T)
    print("Temperaturas (numpy): ", np.linalg.solve(A, b))
    print("Resíduo ||Ax - b||:   ", np.linalg.norm(A @ T - b))
    print()
    # INTERPRETAÇÃO:
    # A matriz é tridiagonal e diagonalmente dominante, típica de problemas
    # de transferência de calor discretizados. Isso garante pivôs não nulos,
    # então o Gauss sem pivoteamento é estável. As três temperaturas
    # coincidem em 5 (unidades do modelo).


def exercicio_3_numerico():
    print("=" * 70)
    print("EXERCÍCIO 3 - Verificação numérica pelo posto")
    print("=" * 70)
    casos = {
        "a) x+y=3, 2x+2y=6": ([[1, 1], [2, 2]], [3, 6]),
        "b) x+y=3, 2x+2y=7": ([[1, 1], [2, 2]], [3, 7]),
        "c) x+y=3, 2x-y=0":  ([[1, 1], [2, -1]], [3, 0]),
    }
    for nome, (A, b) in casos.items():
        print(f"{nome:22s} -> {classificar_sistema(A, b)}")
    print()


# =============================================================================
# EXECUÇÃO
# =============================================================================

if __name__ == "__main__":
    exercicio_3_numerico()
    exercicio_4()
    exercicio_5()
