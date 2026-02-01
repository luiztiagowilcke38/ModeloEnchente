"""
Módulo 21: Modelos de Espaço de Estados
Autor: Luiz Tiago Wilcke
"""
import numpy as np
import pandas as pd
import os

class ModeloEspacoEstados:
    """UCM: Unobserved Components Model - Nível + Tendência + Sazonalidade"""
    def __init__(self, s=12):
        self.s = s  # Período sazonal
        
    def fit(self, serie):
        n = len(serie)
        
        # Nível local (média móvel)
        self.nivel = pd.Series(serie).rolling(30, center=True, min_periods=1).mean().values
        
        # Tendência (regressão linear)
        t = np.arange(n)
        coef = np.polyfit(t, serie, 1)
        self.tendencia = np.polyval(coef, t)
        
        # Sazonalidade
        residuos = serie - self.nivel
        self.sazonal = np.zeros(n)
        for i in range(n):
            mes = i % self.s
            indices_mes = np.arange(mes, n, self.s)
            self.sazonal[i] = np.mean(residuos[indices_mes])
        
        self.variancia_residuo = np.var(serie - self.nivel - self.sazonal)
        return self
    
    def forecast(self, steps=30):
        previsoes = []
        ultimo_nivel = self.nivel[-1]
        tendencia_rate = (self.nivel[-1] - self.nivel[-30]) / 30 if len(self.nivel) > 30 else 0
        
        for i in range(steps):
            saz = self.sazonal[-(self.s - i % self.s)]
            prev = ultimo_nivel + tendencia_rate * i + saz
            previsoes.append(max(0, prev))
        return np.array(previsoes)

def espaco_estados(diretorio_entrada: str = 'dados/brutos', diretorio_saida: str = 'modelos'):
    os.makedirs(diretorio_saida, exist_ok=True)
    print("=" * 60)
    print("MÓDULO 21: ESPAÇO DE ESTADOS")
    print("=" * 60)
    
    df = pd.read_csv(os.path.join(diretorio_entrada, 'vazoes_historicas.csv'))
    
    resultados = []
    for estado in ['SC', 'PR', 'RS']:
        serie = df[df['estado'] == estado]['vazao_m3s'].values[:365*5]  # 5 anos
        
        modelo = ModeloEspacoEstados(s=12)
        modelo.fit(serie)
        previsao = modelo.forecast(30)
        
        resultados.append({
            'estado': estado,
            'variancia_residuo': modelo.variancia_residuo,
            'previsao_30d_media': previsao.mean()
        })
        print(f"[{estado}] Var. residual: {modelo.variancia_residuo:.1f}, Prev. 30d: {previsao.mean():.1f}")
    
    df_ucm = pd.DataFrame(resultados)
    df_ucm.to_csv(os.path.join(diretorio_saida, 'espaco_estados.csv'), index=False)
    
    return {'ucm': df_ucm}

if __name__ == "__main__":
    espaco_estados()
