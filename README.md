# Modelo de Previsão de Enchentes - Sul do Brasil

Sistema avançado de previsão de enchentes para Santa Catarina, Paraná e Rio Grande do Sul utilizando estatística avançada, modelos lineares, séries temporais, redes neurais, hidrologia computacional e equações diferenciais.

**Autor:** Luiz Tiago Wilcke

---

## 📋 Descrição

Este modelo integra **50 módulos** de análise e previsão hidrológica para prever enchentes nos três estados do Sul do Brasil. Inclui projeções de 2026 a 2050 para os municípios mais vulneráveis.

### Estados Analisados
- 🌊 **Santa Catarina (SC)**: Bacias Itajaí-Açu, Tubarão, Araranguá
- 🌊 **Paraná (PR)**: Bacias Iguaçu, Ivaí, Tibagi, Ribeira
- 🌊 **Rio Grande do Sul (RS)**: Bacias Jacuí, Taquari, Caí, Sinos, Guaíba

---

## 🏗️ Estrutura do Projeto

```
ModeloEnchente/
├── src/
│   ├── dados/               # Módulos 1-8: Coleta e processamento
│   ├── estatistica/         # Módulos 9-16: Análise estatística
│   ├── modelos_lineares/    # Módulos 17-22: Regressões
│   ├── series_temporais/    # Módulos 23-30: Séries temporais
│   ├── redes_neurais/       # Módulos 31-40: Deep Learning
│   ├── hidrologia/          # Módulos 41-47: Física e equações
│   ├── ensemble/            # Módulos 48-50: Integração
│   └── visualizacao/        # 30 tipos de gráficos
├── dados/                   # Dados brutos, processados e sintéticos
├── graficos/                # Saída de visualizações
├── modelos/                 # Modelos treinados
├── resultados/              # Previsões e relatórios
├── main.py                  # Pipeline principal
└── README.md
```

---

## 📐 Equações Matemáticas dos Modelos

### Hidrologia Computacional

#### Equações de Saint-Venant (Propagação de Enchentes)
Sistema de equações diferenciais parciais para escoamento de canais:

**Equação da Continuidade:**
$$\frac{\partial A}{\partial t} + \frac{\partial Q}{\partial x} = q$$

**Equação da Quantidade de Movimento:**
$$\frac{\partial Q}{\partial t} + \frac{\partial}{\partial x}\left(\frac{Q^2}{A}\right) + gA\frac{\partial h}{\partial x} = gA(S_0 - S_f)$$

Onde:
- $A$ = Área da seção transversal (m²)
- $Q$ = Vazão (m³/s)
- $q$ = Vazão lateral por unidade de comprimento (m²/s)
- $g$ = Aceleração da gravidade (9.81 m/s²)
- $h$ = Profundidade da água (m)
- $S_0$ = Declividade do fundo
- $S_f$ = Declividade da linha de energia

---

#### Equação de Manning (Velocidade de Escoamento)
$$V = \frac{1}{n} R^{2/3} S^{1/2}$$

$$Q = A \cdot V = \frac{A \cdot R^{2/3} \cdot S^{1/2}}{n}$$

Onde:
- $V$ = Velocidade média (m/s)
- $n$ = Coeficiente de rugosidade de Manning
- $R$ = Raio hidráulico = $A/P$ (m)
- $S$ = Declividade da linha de energia
- $P$ = Perímetro molhado (m)

---

#### Modelo SCS-CN (Chuva-Vazão)
$$Q = \frac{(P - I_a)^2}{(P - I_a) + S}$$

$$S = \frac{25400}{CN} - 254$$

$$I_a = 0.2S$$

Onde:
- $Q$ = Escoamento superficial (mm)
- $P$ = Precipitação total (mm)
- $I_a$ = Abstração inicial (mm)
- $S$ = Retenção potencial máxima (mm)
- $CN$ = Curve Number (0-100)

---

#### Método de Muskingum (Propagação de Cheias)
$$O_2 = C_0 I_2 + C_1 I_1 + C_2 O_1$$

Coeficientes:
$$C_0 = \frac{\Delta t - 2Kx}{2K(1-x) + \Delta t}$$

$$C_1 = \frac{\Delta t + 2Kx}{2K(1-x) + \Delta t}$$

$$C_2 = \frac{2K(1-x) - \Delta t}{2K(1-x) + \Delta t}$$

Onde:
- $O$ = Vazão de saída (m³/s)
- $I$ = Vazão de entrada (m³/s)
- $K$ = Constante de armazenamento (s)
- $x$ = Fator de ponderação (0-0.5)
- $\Delta t$ = Intervalo de tempo (s)

---

#### Equação de Green-Ampt (Infiltração)
$$f(t) = K_s \left(1 + \frac{\psi \Delta \theta}{F(t)}\right)$$

$$F(t) = K_s t + \psi \Delta \theta \ln\left(1 + \frac{F(t)}{\psi \Delta \theta}\right)$$

Onde:
- $f(t)$ = Taxa de infiltração (mm/h)
- $F(t)$ = Infiltração acumulada (mm)
- $K_s$ = Condutividade hidráulica saturada (mm/h)
- $\psi$ = Sucção na frente de molhamento (mm)
- $\Delta \theta$ = Déficit de umidade do solo

---

### Séries Temporais

#### Modelo ARIMA(p,d,q)
$$\phi(B)(1-B)^d X_t = \theta(B)\varepsilon_t$$

Expandido:
$$(1 - \phi_1 B - \phi_2 B^2 - \cdots - \phi_p B^p)(1-B)^d X_t = (1 + \theta_1 B + \theta_2 B^2 + \cdots + \theta_q B^q)\varepsilon_t$$

Onde:
- $B$ = Operador de retardo ($B X_t = X_{t-1}$)
- $\phi_i$ = Parâmetros autoregressivos
- $\theta_j$ = Parâmetros de média móvel
- $\varepsilon_t$ = Ruído branco ~ $N(0, \sigma^2)$

---

#### Modelo GARCH(1,1) (Volatilidade de Vazões)
$$\sigma_t^2 = \omega + \alpha \varepsilon_{t-1}^2 + \beta \sigma_{t-1}^2$$

Onde:
- $\sigma_t^2$ = Variância condicional
- $\omega$ = Constante ($\omega > 0$)
- $\alpha$ = Coeficiente ARCH ($\alpha \geq 0$)
- $\beta$ = Coeficiente GARCH ($\beta \geq 0$)
- Condição: $\alpha + \beta < 1$

---

#### Expoente de Hurst (Memória Longa)
$$E\left[\frac{R(n)}{S(n)}\right] = Cn^H$$

Onde:
- $R(n)$ = Amplitude (máx - mín) da série acumulada
- $S(n)$ = Desvio padrão da série
- $H$ = Expoente de Hurst (0 < H < 1)
  - $H = 0.5$: Processo aleatório
  - $H > 0.5$: Memória longa (persistência)
  - $H < 0.5$: Anti-persistência

---

### Redes Neurais

#### LSTM (Long Short-Term Memory)
$$f_t = \sigma(W_f \cdot [h_{t-1}, x_t] + b_f)$$
$$i_t = \sigma(W_i \cdot [h_{t-1}, x_t] + b_i)$$
$$\tilde{C}_t = \tanh(W_C \cdot [h_{t-1}, x_t] + b_C)$$
$$C_t = f_t \odot C_{t-1} + i_t \odot \tilde{C}_t$$
$$o_t = \sigma(W_o \cdot [h_{t-1}, x_t] + b_o)$$
$$h_t = o_t \odot \tanh(C_t)$$

Onde:
- $f_t$ = Forget gate
- $i_t$ = Input gate
- $o_t$ = Output gate
- $C_t$ = Estado da célula
- $h_t$ = Estado oculto
- $\sigma$ = Função sigmoide
- $\odot$ = Multiplicação elemento a elemento

---

#### GRU (Gated Recurrent Unit)
$$z_t = \sigma(W_z \cdot [h_{t-1}, x_t])$$
$$r_t = \sigma(W_r \cdot [h_{t-1}, x_t])$$
$$\tilde{h}_t = \tanh(W \cdot [r_t \odot h_{t-1}, x_t])$$
$$h_t = (1 - z_t) \odot h_{t-1} + z_t \odot \tilde{h}_t$$

---

#### Transformer Attention
$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$

Multi-Head:
$$\text{MultiHead}(Q, K, V) = \text{Concat}(\text{head}_1, \ldots, \text{head}_h)W^O$$

---

#### Physics-Informed Neural Network (PINN)
Função de perda:
$$\mathcal{L} = \mathcal{L}_{data} + \lambda \mathcal{L}_{physics}$$

$$\mathcal{L}_{physics} = \left\| \frac{\partial A}{\partial t} + \frac{\partial Q}{\partial x} - q \right\|^2$$

---

### Estatística

#### Distribuição de Gumbel (Valores Extremos)
$$F(x) = \exp\left(-\exp\left(-\frac{x - \mu}{\beta}\right)\right)$$

$$f(x) = \frac{1}{\beta}\exp\left(-\frac{x-\mu}{\beta} - \exp\left(-\frac{x-\mu}{\beta}\right)\right)$$

---

#### GEV (Generalized Extreme Value)
$$F(x) = \exp\left(-\left[1 + \xi\left(\frac{x-\mu}{\sigma}\right)\right]^{-1/\xi}\right)$$

Casos especiais:
- $\xi = 0$: Gumbel
- $\xi > 0$: Fréchet
- $\xi < 0$: Weibull

---

#### Tempo de Retorno
$$T = \frac{1}{1 - F(x)} = \frac{1}{P(\text{excedência})}$$

Ou inversamente:
$$x_T = \mu - \beta \ln\left(-\ln\left(1 - \frac{1}{T}\right)\right)$$

---

### Modelos de Regressão

#### Ridge Regression
$$\hat{\beta}_{ridge} = \arg\min_\beta \left\{ \sum_{i=1}^n (y_i - x_i^T\beta)^2 + \lambda \sum_{j=1}^p \beta_j^2 \right\}$$

Solução:
$$\hat{\beta}_{ridge} = (X^TX + \lambda I)^{-1}X^Ty$$

---

#### Lasso Regression
$$\hat{\beta}_{lasso} = \arg\min_\beta \left\{ \sum_{i=1}^n (y_i - x_i^T\beta)^2 + \lambda \sum_{j=1}^p |\beta_j| \right\}$$

---

#### Elastic Net
$$\hat{\beta}_{elastic} = \arg\min_\beta \left\{ \|y - X\beta\|_2^2 + \lambda_1 \|\beta\|_1 + \lambda_2 \|\beta\|_2^2 \right\}$$

---

## 📊 50 Módulos Implementados

### Fase 1: Dados (M01-M08)
| Módulo | Descrição |
|--------|-----------|
| M01 | Coleta de dados hidrológicos (HIDROWEB/ANA) |
| M02 | Dados pluviométricos diários |
| M03 | Estações fluviométricas e metadados |
| M04 | Dados geográficos das bacias |
| M05 | Dados meteorológicos |
| M06 | Limpeza e tratamento de dados |
| M07 | Feature engineering hidrológico |
| M08 | Geração de dados sintéticos (Monte Carlo) |

### Fase 2: Estatística Avançada (M09-M16)
| Módulo | Descrição |
|--------|-----------|
| M09 | Análise exploratória de dados |
| M10 | Distribuições: Gumbel, GEV, Log-Pearson III |
| M11 | Análise de frequência de cheias |
| M12 | Correlação espacial (variograma, Moran's I) |
| M13 | Cálculo de tempo de retorno |
| M14 | Simulação Monte Carlo |
| M15 | Testes: Mann-Kendall, Pettitt, K-S |
| M16 | Bootstrap e validação cruzada |

### Fase 3: Modelos Lineares (M17-M22)
| Módulo | Descrição |
|--------|-----------|
| M17 | Regressão linear múltipla |
| M18 | ARIMA/SARIMA |
| M19 | Ridge, Lasso, Elastic Net |
| M20 | Regressão espacial |
| M21 | Modelos de espaço de estados |
| M22 | Filtro de Kalman |

### Fase 4: Séries Temporais (M23-M30)
| Módulo | Descrição |
|--------|-----------|
| M23 | Decomposição STL e Wavelet |
| M24 | Prophet para hidrologia |
| M25 | VAR - Vetores autoregressivos |
| M26 | GARCH para volatilidade |
| M27 | Modelos de mudança de regime (Markov) |
| M28 | Análise espectral (FFT) |
| M29 | Cointegração (Johansen) |
| M30 | ARFIMA - Memória longa (Hurst) |

### Fase 5: Redes Neurais (M31-M40)
| Módulo | Descrição |
|--------|-----------|
| M31 | LSTM (3 camadas) |
| M32 | GRU bidirecional |
| M33 | Transformer com attention |
| M34 | Temporal attention mechanism |
| M35 | ConvLSTM espacial |
| M36 | Ensemble de redes |
| M37 | RNN profunda com residual |
| M38 | Graph Neural Network |
| M39 | Physics-Informed NN (PINN) |
| M40 | MC Dropout para incerteza |

### Fase 6: Hidrologia e Física (M41-M47)
| Módulo | Equação |
|--------|---------|
| M41 | Saint-Venant |
| M42 | Onda cinemática |
| M43 | Manning |
| M44 | Hidrograma unitário (SCS, Snyder) |
| M45 | SCS-CN |
| M46 | Muskingum-Cunge |
| M47 | Green-Ampt |

### Fase 7: Ensemble e Integração (M48-M50)
| Módulo | Descrição |
|--------|-----------|
| M48 | Meta-learning ensemble |
| M49 | Sistema de alerta + Projeção 2026-2050 |
| M50 | Orquestração do pipeline |

---

## 📈 30 Tipos de Gráficos

### Gráficos Básicos (1-15)
1. Hidrograma de cheias
2. Mapa de risco por município
3. Série temporal com IC
4. Curva de permanência
5. Heatmap de correlação
6. Decomposição STL
7. Distribuições de probabilidade
8. Curva ROC
9. Comparativo de modelos
10. Análise de resíduos
11. Projeção de cenários
12. Mapa de bacias
13. Balanço hídrico
14. Radar de métricas
15. Evolução por município

### Gráficos de Municípios (16-30)
16. Mapa de calor (município × ano)
17. Timeline crítica
18. População exposta
19. Danos econômicos
20. Ranking de vulnerabilidade
21. Comparativo de bacias
22. Previsão detalhada SC
23. Previsão detalhada PR
24. Previsão detalhada RS
25. Frequência por década
26. Scatter população × risco
27. Boxplot por estado
28. Treemap de municípios
29. Alertas por ano
30. Sumário do modelo

---

## 🌊 Municípios Analisados (30 total)

### Santa Catarina
Blumenau, Itajaí, Brusque, Rio do Sul, Tubarão, Joinville, Jaraguá do Sul, Gaspar, Ilhota, Timbó

### Paraná
União da Vitória, Porto União, Curitiba, São José dos Pinhais, Antonina, Morretes, Guaratuba, Rio Negro, Lapa, Araucária

### Rio Grande do Sul
Porto Alegre, Canoas, São Leopoldo, Novo Hamburgo, Lajeado, Estrela, Encantado, Montenegro, Eldorado do Sul, Guaíba

---

## 🚀 Instalação e Uso

### Requisitos
```bash
pip install numpy pandas scipy scikit-learn matplotlib seaborn
```

### Execução
```bash
cd ModeloEnchente
python main.py
python src/visualizacao/graficos_municipios.py
```

---

## 📊 Projeção 2026-2050

O modelo gera projeções de risco de enchentes para os próximos 25 anos, considerando:
- Cenários climáticos (RCP 2.6, 4.5, 8.5)
- Crescimento urbano
- Histórico de eventos

**Saída:** `resultados/projecao_enchentes_2026_2050.csv`

---

## 📁 Arquivos de Saída

| Arquivo | Descrição |
|---------|-----------|
| `dados/brutos/vazoes_historicas.csv` | Séries de vazão |
| `dados/brutos/precipitacao_diaria.csv` | Precipitação |
| `resultados/projecao_enchentes_2026_2050.csv` | Projeções |
| `graficos/*.png` | 30 visualizações |

---

## 👤 Autor

**Luiz Tiago Wilcke**

---

## 📄 Licença

Este projeto é disponibilizado para fins educacionais e de pesquisa.
