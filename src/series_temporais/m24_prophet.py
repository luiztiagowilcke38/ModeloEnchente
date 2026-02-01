"""
Módulo 24: Prophet para Hidrologia
Autor: Luiz Tiago Wilcke
"""
import numpy as np
import pandas as pd
import os

class ProphetSimplificado:
    """Modelo tipo Prophet simplificado para séries hidrológicas"""
    def __init__(self, changepoint_prior=0.05):
        self.changepoint_prior = changepoint_prior
        
    def fit(self, df):
        self.df = df.copy()
        self.media = df['y'].mean()
        self.std = df['y'].std()
        
        # Tendência linear por partes
        df['t'] = np.arange(len(df))
        coef = np.polyfit(df['t'], df['y'], 1)
        self.tendencia_coef = coef
        
        # Sazonalidade anual
        df['dia_ano'] = df['ds'].dt.dayofyear
        self.sazonal = df.groupby('dia_ano')['y'].mean().to_dict()
        
        return self
    
    def predict(self, df_futuro):
        n = len(df_futuro)
        t_start = len(self.df)
        
        previsoes = []
        for i, row in df_futuro.iterrows():
            t = t_start + i
            tendencia = np.polyval(self.tendencia_coef, t)
            
            dia = row['ds'].dayofyear
            sazonal = self.sazonal.get(dia, self.media)
            
            prev = tendencia * 0.3 + sazonal * 0.7
            prev += np.random.normal(0, self.std * 0.1)
            previsoes.append(max(0, prev))
        
        return pd.DataFrame({'ds': df_futuro['ds'], 'yhat': previsoes})

def prophet_hidrologia(diretorio_entrada: str = 'dados/brutos', diretorio_saida: str = 'modelos'):
    os.makedirs(diretorio_saida, exist_ok=True)
    print("=" * 60)
    print("MÓDULO 24: PROPHET HIDROLÓGICO")
    print("=" * 60)
    
    df = pd.read_csv(os.path.join(diretorio_entrada, 'vazoes_historicas.csv'))
    df['data'] = pd.to_datetime(df['data'])
    
    resultados = []
    for estado in ['SC', 'PR', 'RS']:
        df_est = df[df['estado'] == estado][['data', 'vazao_m3s']].copy()
        df_est.columns = ['ds', 'y']
        
        modelo = ProphetSimplificado()
        modelo.fit(df_est)
        
        # Previsão 90 dias
        ultima_data = df_est['ds'].max()
        futuro = pd.DataFrame({
            'ds': pd.date_range(ultima_data + pd.Timedelta(days=1), periods=90, freq='D')
        })
        previsao = modelo.predict(futuro)
        
        resultados.append({
            'estado': estado,
            'previsao_90d_media': previsao['yhat'].mean(),
            'previsao_90d_max': previsao['yhat'].max()
        })
        print(f"[{estado}] Prev. 90d: média={previsao['yhat'].mean():.1f}, máx={previsao['yhat'].max():.1f}")
    
    df_prophet = pd.DataFrame(resultados)
    df_prophet.to_csv(os.path.join(diretorio_saida, 'prophet.csv'), index=False)
    
    return {'prophet': df_prophet}

if __name__ == "__main__":
    prophet_hidrologia()
