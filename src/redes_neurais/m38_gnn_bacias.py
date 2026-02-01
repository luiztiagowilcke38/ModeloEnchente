"""
Módulo 38: Graph Neural Network para Bacias
Autor: Luiz Tiago Wilcke
"""
import numpy as np
import pandas as pd
import os

np.random.seed(380)

class GNNBacias:
    """Graph Neural Network para topologia de rede hidrográfica"""
    def __init__(self, n_nodos=10):
        self.n_nodos = n_nodos
        
    def criar_grafo_bacia(self, n_estacoes):
        """Cria matriz de adjacência para rede de drenagem"""
        # Estrutura de árvore (montante -> jusante)
        adj = np.zeros((n_estacoes, n_estacoes))
        for i in range(1, n_estacoes):
            pai = max(0, i - np.random.randint(1, 3))
            adj[pai, i] = 1
        return adj
    
    def message_passing(self, features, adj, n_iter=3):
        """Propagação de mensagens entre nós"""
        h = features.copy()
        for _ in range(n_iter):
            messages = adj @ h
            h = np.tanh(h + messages * 0.5)
        return h
    
    def fit(self, estacoes_df):
        n = min(len(estacoes_df), self.n_nodos)
        self.adj = self.criar_grafo_bacia(n)
        self.n_estacoes = n
        return self
    
    def predict(self, features):
        h = self.message_passing(features[:self.n_estacoes], self.adj)
        return h

def gnn_bacias(diretorio_entrada: str = 'dados/brutos', diretorio_saida: str = 'modelos'):
    os.makedirs(diretorio_saida, exist_ok=True)
    print("=" * 60)
    print("MÓDULO 38: GRAPH NEURAL NETWORK")
    print("=" * 60)
    
    df_est = pd.read_csv(os.path.join(diretorio_entrada, 'estacoes_detalhadas.csv'))
    
    resultados = []
    for estado in ['SC', 'PR', 'RS']:
        df_e = df_est[df_est['estado'] == estado]
        
        gnn = GNNBacias(n_nodos=min(15, len(df_e)))
        gnn.fit(df_e)
        
        features = np.random.randn(gnn.n_estacoes)
        h_out = gnn.predict(features)
        
        resultados.append({
            'estado': estado,
            'n_nos': gnn.n_estacoes,
            'n_arestas': gnn.adj.sum(),
            'embedding_media': h_out.mean()
        })
        print(f"[{estado}] GNN: {gnn.n_estacoes} nós, {int(gnn.adj.sum())} arestas")
    
    df_gnn = pd.DataFrame(resultados)
    df_gnn.to_csv(os.path.join(diretorio_saida, 'gnn.csv'), index=False)
    
    return {'gnn': df_gnn}

if __name__ == "__main__":
    gnn_bacias()
