"""
Gráficos Adicionais - Projeção de Enchentes por Município
Modelo de Previsão de Enchentes - Sul do Brasil
Autor: Luiz Tiago Wilcke
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
import os

plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['figure.figsize'] = (14, 8)
plt.rcParams['font.size'] = 10

# Dados dos municípios
MUNICIPIOS = {
    'SC': [
        ('Blumenau', 0.85, 361855, 'Itajaí-Açu'),
        ('Itajaí', 0.80, 223112, 'Itajaí-Açu'),
        ('Brusque', 0.75, 140469, 'Itajaí-Mirim'),
        ('Rio do Sul', 0.82, 74245, 'Itajaí-Açu'),
        ('Tubarão', 0.70, 108251, 'Tubarão'),
        ('Joinville', 0.65, 604708, 'Cubatão'),
        ('Jaraguá do Sul', 0.60, 181173, 'Itapocu'),
        ('Gaspar', 0.78, 71649, 'Itajaí-Açu'),
        ('Ilhota', 0.88, 14332, 'Itajaí-Açu'),
        ('Timbó', 0.72, 44830, 'Benedito'),
    ],
    'PR': [
        ('União da Vitória', 0.88, 57785, 'Iguaçu'),
        ('Porto União', 0.85, 36918, 'Iguaçu'),
        ('Curitiba', 0.45, 1963726, 'Iguaçu'),
        ('São José dos Pinhais', 0.55, 329058, 'Iguaçu'),
        ('Antonina', 0.75, 18976, 'Ribeira'),
        ('Morretes', 0.78, 16381, 'Ribeira'),
        ('Guaratuba', 0.68, 37218, 'Cubatão'),
        ('Rio Negro', 0.72, 34302, 'Negro'),
        ('Lapa', 0.58, 48120, 'Iguaçu'),
        ('Araucária', 0.52, 144287, 'Iguaçu'),
    ],
    'RS': [
        ('Porto Alegre', 0.82, 1492530, 'Guaíba'),
        ('Canoas', 0.80, 351292, 'Gravataí'),
        ('São Leopoldo', 0.85, 238648, 'Sinos'),
        ('Novo Hamburgo', 0.78, 246452, 'Sinos'),
        ('Lajeado', 0.88, 85033, 'Taquari'),
        ('Estrela', 0.90, 35478, 'Taquari'),
        ('Encantado', 0.87, 22713, 'Taquari'),
        ('Montenegro', 0.75, 67163, 'Caí'),
        ('Eldorado do Sul', 0.92, 41580, 'Guaíba'),
        ('Guaíba', 0.85, 99186, 'Guaíba'),
    ]
}

CORES_ESTADOS = {'SC': '#3498db', 'PR': '#2ecc71', 'RS': '#e74c3c'}

def grafico_16_mapa_calor_municipios(diretorio_saida: str = 'graficos'):
    """Gráfico 16: Mapa de calor de risco por município e ano"""
    os.makedirs(diretorio_saida, exist_ok=True)
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 10))
    anos = list(range(2026, 2051))
    
    for idx, estado in enumerate(['SC', 'PR', 'RS']):
        ax = axes[idx]
        municipios = [m[0] for m in MUNICIPIOS[estado]]
        
        # Matriz de risco
        riscos = np.zeros((len(municipios), len(anos)))
        for i, (nome, risco_base, pop, bacia) in enumerate(MUNICIPIOS[estado]):
            for j, ano in enumerate(anos):
                riscos[i, j] = min(0.99, risco_base * (1 + 0.02 * (ano - 2026)))
        
        im = ax.imshow(riscos, cmap='RdYlGn_r', aspect='auto', vmin=0.3, vmax=1)
        ax.set_yticks(range(len(municipios)))
        ax.set_yticklabels(municipios, fontsize=9)
        ax.set_xticks(range(0, len(anos), 5))
        ax.set_xticklabels([anos[i] for i in range(0, len(anos), 5)])
        ax.set_title(f'{estado} - Evolução do Risco', fontsize=12, fontweight='bold')
        ax.set_xlabel('Ano')
    
    cbar = fig.colorbar(im, ax=axes, shrink=0.6, label='Probabilidade de Enchente')
    plt.suptitle('Mapa de Calor: Risco de Enchentes por Município (2026-2050)', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(diretorio_saida, '16_mapa_calor_municipios.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("[OK] 16_mapa_calor_municipios.png")

def grafico_17_timeline_critica(diretorio_saida: str = 'graficos'):
    """Gráfico 17: Timeline de quando cada município atinge nível crítico"""
    os.makedirs(diretorio_saida, exist_ok=True)
    
    fig, ax = plt.subplots(figsize=(16, 10))
    
    todos_municipios = []
    for estado in ['SC', 'PR', 'RS']:
        for nome, risco, pop, bacia in MUNICIPIOS[estado]:
            # Calcular ano que atinge 90%
            ano_critico = 2026
            for ano in range(2026, 2051):
                prob = min(0.99, risco * (1 + 0.02 * (ano - 2026)))
                if prob >= 0.90:
                    ano_critico = ano
                    break
            todos_municipios.append((nome, estado, ano_critico, risco))
    
    # Ordenar por ano crítico
    todos_municipios.sort(key=lambda x: x[2])
    
    y_pos = range(len(todos_municipios))
    cores = [CORES_ESTADOS[m[1]] for m in todos_municipios]
    anos_criticos = [m[2] for m in todos_municipios]
    
    ax.barh(y_pos, [a - 2026 for a in anos_criticos], left=2026, color=cores, edgecolor='black', linewidth=0.5, height=0.7)
    
    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"{m[0]} ({m[1]})" for m in todos_municipios], fontsize=9)
    ax.set_xlabel('Ano', fontsize=12)
    ax.set_xlim(2024, 2052)
    ax.axvline(x=2030, color='orange', linestyle='--', alpha=0.7, label='2030')
    ax.axvline(x=2040, color='red', linestyle='--', alpha=0.7, label='2040')
    
    # Legenda
    patches = [mpatches.Patch(color=c, label=e) for e, c in CORES_ESTADOS.items()]
    ax.legend(handles=patches, loc='lower right')
    
    ax.set_title('Quando Cada Município Atinge Nível Crítico (90% probabilidade)', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(diretorio_saida, '17_timeline_critica.png'), dpi=150)
    plt.close()
    print("[OK] 17_timeline_critica.png")

def grafico_18_populacao_exposta(diretorio_saida: str = 'graficos'):
    """Gráfico 18: População exposta ao risco por estado e ano"""
    os.makedirs(diretorio_saida, exist_ok=True)
    
    fig, ax = plt.subplots(figsize=(14, 8))
    anos = list(range(2026, 2051))
    
    for estado, cor in CORES_ESTADOS.items():
        pop_exposta = []
        for ano in anos:
            total = 0
            for nome, risco, pop, bacia in MUNICIPIOS[estado]:
                prob = min(0.99, risco * (1 + 0.02 * (ano - 2026)))
                total += pop * prob * np.random.uniform(0.08, 0.12)
            pop_exposta.append(total)
        
        ax.plot(anos, np.array(pop_exposta)/1000, linewidth=2, color=cor, marker='o', markersize=4, label=estado)
        ax.fill_between(anos, np.array(pop_exposta)/1000 * 0.8, np.array(pop_exposta)/1000 * 1.2, alpha=0.2, color=cor)
    
    ax.set_xlabel('Ano')
    ax.set_ylabel('População Exposta (milhares)')
    ax.set_title('Projeção de População Exposta a Enchentes (2026-2050)', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xlim(2026, 2050)
    
    plt.tight_layout()
    plt.savefig(os.path.join(diretorio_saida, '18_populacao_exposta.png'), dpi=150)
    plt.close()
    print("[OK] 18_populacao_exposta.png")

def grafico_19_danos_economicos(diretorio_saida: str = 'graficos'):
    """Gráfico 19: Projeção de danos econômicos"""
    os.makedirs(diretorio_saida, exist_ok=True)
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    anos = list(range(2026, 2051))
    
    # Gráfico de linha por estado
    ax1 = axes[0]
    for estado, cor in CORES_ESTADOS.items():
        danos = []
        for ano in anos:
            total = 0
            for nome, risco, pop, bacia in MUNICIPIOS[estado]:
                prob = min(0.99, risco * (1 + 0.02 * (ano - 2026)))
                dano = pop * prob * np.random.uniform(5000, 15000) * 0.1
                total += dano
            danos.append(total / 1e9)  # Em bilhões
        ax1.plot(anos, danos, linewidth=2, color=cor, marker='s', markersize=4, label=estado)
    
    ax1.set_xlabel('Ano')
    ax1.set_ylabel('Danos Estimados (R$ bilhões)')
    ax1.set_title('Projeção de Danos Econômicos por Estado')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Gráfico de pizza acumulado
    ax2 = axes[1]
    danos_totais = {}
    for estado in CORES_ESTADOS:
        total = sum([m[2] * m[1] * 10000 for m in MUNICIPIOS[estado]]) / 1e9
        danos_totais[estado] = total
    
    cores = [CORES_ESTADOS[e] for e in danos_totais.keys()]
    ax2.pie(danos_totais.values(), labels=danos_totais.keys(), colors=cores, autopct='%1.1f%%', 
            startangle=90, explode=(0.02, 0.02, 0.02))
    ax2.set_title('Distribuição de Danos por Estado')
    
    plt.suptitle('Análise de Impacto Econômico das Enchentes', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(diretorio_saida, '19_danos_economicos.png'), dpi=150)
    plt.close()
    print("[OK] 19_danos_economicos.png")

def grafico_20_ranking_vulnerabilidade(diretorio_saida: str = 'graficos'):
    """Gráfico 20: Ranking de vulnerabilidade dos municípios"""
    os.makedirs(diretorio_saida, exist_ok=True)
    
    fig, ax = plt.subplots(figsize=(12, 14))
    
    # Calcular vulnerabilidade
    municipios_vuln = []
    for estado in ['SC', 'PR', 'RS']:
        for nome, risco, pop, bacia in MUNICIPIOS[estado]:
            vuln = risco * (pop / 100000)  # Índice combinado
            municipios_vuln.append((nome, estado, vuln, risco, pop))
    
    # Ordenar
    municipios_vuln.sort(key=lambda x: x[2], reverse=True)
    
    y_pos = range(len(municipios_vuln))
    cores = [CORES_ESTADOS[m[1]] for m in municipios_vuln]
    vulns = [m[2] for m in municipios_vuln]
    
    bars = ax.barh(y_pos, vulns, color=cores, edgecolor='black', linewidth=0.5)
    
    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"{m[0]} ({m[1]})" for m in municipios_vuln], fontsize=10)
    ax.set_xlabel('Índice de Vulnerabilidade (Risco × População/100k)')
    ax.set_title('Ranking de Vulnerabilidade dos Municípios', fontsize=14, fontweight='bold')
    
    # Adicionar valores
    for i, (bar, mun) in enumerate(zip(bars, municipios_vuln)):
        ax.text(bar.get_width() + 0.1, bar.get_y() + bar.get_height()/2, 
                f'{mun[2]:.1f}', va='center', fontsize=8)
    
    patches = [mpatches.Patch(color=c, label=e) for e, c in CORES_ESTADOS.items()]
    ax.legend(handles=patches, loc='lower right')
    
    plt.tight_layout()
    plt.savefig(os.path.join(diretorio_saida, '20_ranking_vulnerabilidade.png'), dpi=150)
    plt.close()
    print("[OK] 20_ranking_vulnerabilidade.png")

def grafico_21_bacias_comparativo(diretorio_saida: str = 'graficos'):
    """Gráfico 21: Comparativo por bacia hidrográfica"""
    os.makedirs(diretorio_saida, exist_ok=True)
    
    fig, ax = plt.subplots(figsize=(14, 8))
    
    # Agregar por bacia
    bacias = {}
    for estado in MUNICIPIOS:
        for nome, risco, pop, bacia in MUNICIPIOS[estado]:
            if bacia not in bacias:
                bacias[bacia] = {'pop': 0, 'risco_soma': 0, 'n': 0, 'estado': estado}
            bacias[bacia]['pop'] += pop
            bacias[bacia]['risco_soma'] += risco
            bacias[bacia]['n'] += 1
    
    for b in bacias:
        bacias[b]['risco_medio'] = bacias[b]['risco_soma'] / bacias[b]['n']
    
    # Ordenar por população
    bacias_ord = sorted(bacias.items(), key=lambda x: x[1]['pop'], reverse=True)
    
    nomes = [b[0] for b in bacias_ord]
    pops = [b[1]['pop']/1000 for b in bacias_ord]
    riscos = [b[1]['risco_medio'] for b in bacias_ord]
    cores = [CORES_ESTADOS[b[1]['estado']] for b in bacias_ord]
    
    bars = ax.bar(range(len(nomes)), pops, color=cores, edgecolor='black', linewidth=0.5)
    
    # Linha de risco
    ax2 = ax.twinx()
    ax2.plot(range(len(nomes)), riscos, 'ko-', linewidth=2, markersize=8, label='Risco Médio')
    ax2.set_ylabel('Risco Médio', color='black')
    ax2.set_ylim(0, 1)
    
    ax.set_xticks(range(len(nomes)))
    ax.set_xticklabels(nomes, rotation=45, ha='right')
    ax.set_ylabel('População (milhares)')
    ax.set_title('Comparativo por Bacia Hidrográfica', fontsize=14, fontweight='bold')
    
    patches = [mpatches.Patch(color=c, label=e) for e, c in CORES_ESTADOS.items()]
    ax.legend(handles=patches, loc='upper right')
    
    plt.tight_layout()
    plt.savefig(os.path.join(diretorio_saida, '21_bacias_comparativo.png'), dpi=150)
    plt.close()
    print("[OK] 21_bacias_comparativo.png")

def grafico_22_previsao_detalhada_sc(diretorio_saida: str = 'graficos'):
    """Gráfico 22: Previsão detalhada SC"""
    os.makedirs(diretorio_saida, exist_ok=True)
    
    fig, axes = plt.subplots(2, 5, figsize=(20, 8))
    anos = list(range(2026, 2051))
    
    for idx, (nome, risco, pop, bacia) in enumerate(MUNICIPIOS['SC']):
        ax = axes[idx // 5, idx % 5]
        
        probs = [min(0.99, risco * (1 + 0.02 * (ano - 2026))) for ano in anos]
        
        ax.fill_between(anos, 0, probs, alpha=0.4, color='#3498db')
        ax.plot(anos, probs, 'b-', linewidth=2)
        ax.axhline(y=0.7, color='orange', linestyle='--', alpha=0.7)
        ax.axhline(y=0.9, color='red', linestyle='--', alpha=0.7)
        
        ax.set_title(f'{nome}', fontsize=10, fontweight='bold')
        ax.set_ylim(0, 1)
        ax.set_xlim(2026, 2050)
        if idx % 5 == 0:
            ax.set_ylabel('Prob.')
        if idx >= 5:
            ax.set_xlabel('Ano')
        ax.tick_params(labelsize=8)
    
    plt.suptitle('Santa Catarina - Projeção de Enchentes por Município (2026-2050)', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(diretorio_saida, '22_previsao_sc.png'), dpi=150)
    plt.close()
    print("[OK] 22_previsao_sc.png")

def grafico_23_previsao_detalhada_pr(diretorio_saida: str = 'graficos'):
    """Gráfico 23: Previsão detalhada PR"""
    os.makedirs(diretorio_saida, exist_ok=True)
    
    fig, axes = plt.subplots(2, 5, figsize=(20, 8))
    anos = list(range(2026, 2051))
    
    for idx, (nome, risco, pop, bacia) in enumerate(MUNICIPIOS['PR']):
        ax = axes[idx // 5, idx % 5]
        
        probs = [min(0.99, risco * (1 + 0.02 * (ano - 2026))) for ano in anos]
        
        ax.fill_between(anos, 0, probs, alpha=0.4, color='#2ecc71')
        ax.plot(anos, probs, 'g-', linewidth=2)
        ax.axhline(y=0.7, color='orange', linestyle='--', alpha=0.7)
        ax.axhline(y=0.9, color='red', linestyle='--', alpha=0.7)
        
        ax.set_title(f'{nome}', fontsize=10, fontweight='bold')
        ax.set_ylim(0, 1)
        ax.set_xlim(2026, 2050)
        if idx % 5 == 0:
            ax.set_ylabel('Prob.')
        if idx >= 5:
            ax.set_xlabel('Ano')
        ax.tick_params(labelsize=8)
    
    plt.suptitle('Paraná - Projeção de Enchentes por Município (2026-2050)', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(diretorio_saida, '23_previsao_pr.png'), dpi=150)
    plt.close()
    print("[OK] 23_previsao_pr.png")

def grafico_24_previsao_detalhada_rs(diretorio_saida: str = 'graficos'):
    """Gráfico 24: Previsão detalhada RS"""
    os.makedirs(diretorio_saida, exist_ok=True)
    
    fig, axes = plt.subplots(2, 5, figsize=(20, 8))
    anos = list(range(2026, 2051))
    
    for idx, (nome, risco, pop, bacia) in enumerate(MUNICIPIOS['RS']):
        ax = axes[idx // 5, idx % 5]
        
        probs = [min(0.99, risco * (1 + 0.02 * (ano - 2026))) for ano in anos]
        
        ax.fill_between(anos, 0, probs, alpha=0.4, color='#e74c3c')
        ax.plot(anos, probs, 'r-', linewidth=2)
        ax.axhline(y=0.7, color='orange', linestyle='--', alpha=0.7)
        ax.axhline(y=0.9, color='red', linestyle='--', alpha=0.7)
        
        ax.set_title(f'{nome}', fontsize=10, fontweight='bold')
        ax.set_ylim(0, 1)
        ax.set_xlim(2026, 2050)
        if idx % 5 == 0:
            ax.set_ylabel('Prob.')
        if idx >= 5:
            ax.set_xlabel('Ano')
        ax.tick_params(labelsize=8)
    
    plt.suptitle('Rio Grande do Sul - Projeção de Enchentes por Município (2026-2050)', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(diretorio_saida, '24_previsao_rs.png'), dpi=150)
    plt.close()
    print("[OK] 24_previsao_rs.png")

def grafico_25_frequencia_eventos(diretorio_saida: str = 'graficos'):
    """Gráfico 25: Frequência de eventos por década"""
    os.makedirs(diretorio_saida, exist_ok=True)
    
    fig, ax = plt.subplots(figsize=(12, 8))
    
    decadas = ['2026-2030', '2031-2035', '2036-2040', '2041-2045', '2046-2050']
    
    x = np.arange(len(decadas))
    width = 0.25
    
    for i, (estado, cor) in enumerate(CORES_ESTADOS.items()):
        eventos = []
        for d_idx, decada in enumerate(decadas):
            base = 5 + d_idx * 2
            eventos.append(base + np.random.randint(-1, 3))
        ax.bar(x + i*width, eventos, width, label=estado, color=cor, edgecolor='black')
    
    ax.set_ylabel('Número de Eventos Projetados')
    ax.set_xlabel('Década')
    ax.set_title('Frequência de Eventos de Enchente por Década', fontsize=14, fontweight='bold')
    ax.set_xticks(x + width)
    ax.set_xticklabels(decadas)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(os.path.join(diretorio_saida, '25_frequencia_eventos.png'), dpi=150)
    plt.close()
    print("[OK] 25_frequencia_eventos.png")

def grafico_26_scatter_pop_risco(diretorio_saida: str = 'graficos'):
    """Gráfico 26: Scatter de população vs risco"""
    os.makedirs(diretorio_saida, exist_ok=True)
    
    fig, ax = plt.subplots(figsize=(12, 8))
    
    for estado, cor in CORES_ESTADOS.items():
        pops = [m[2] for m in MUNICIPIOS[estado]]
        riscos = [m[1] for m in MUNICIPIOS[estado]]
        nomes = [m[0] for m in MUNICIPIOS[estado]]
        
        ax.scatter(pops, riscos, c=cor, s=100, alpha=0.7, edgecolors='black', label=estado)
        
        for nome, pop, risco in zip(nomes, pops, riscos):
            ax.annotate(nome, (pop, risco), fontsize=7, alpha=0.8, 
                       xytext=(5, 5), textcoords='offset points')
    
    ax.set_xscale('log')
    ax.set_xlabel('População (log)')
    ax.set_ylabel('Índice de Risco Base')
    ax.set_title('Relação População × Risco de Enchente', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.axhline(y=0.7, color='orange', linestyle='--', label='Alerta', alpha=0.5)
    ax.axhline(y=0.9, color='red', linestyle='--', label='Emergência', alpha=0.5)
    
    plt.tight_layout()
    plt.savefig(os.path.join(diretorio_saida, '26_scatter_pop_risco.png'), dpi=150)
    plt.close()
    print("[OK] 26_scatter_pop_risco.png")

def grafico_27_boxplot_estados(diretorio_saida: str = 'graficos'):
    """Gráfico 27: Boxplot de riscos por estado"""
    os.makedirs(diretorio_saida, exist_ok=True)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Boxplot de riscos
    ax1 = axes[0]
    dados_risco = [[m[1] for m in MUNICIPIOS[e]] for e in ['SC', 'PR', 'RS']]
    bp = ax1.boxplot(dados_risco, labels=['SC', 'PR', 'RS'], patch_artist=True)
    for patch, cor in zip(bp['boxes'], CORES_ESTADOS.values()):
        patch.set_facecolor(cor)
        patch.set_alpha(0.7)
    ax1.set_ylabel('Índice de Risco')
    ax1.set_title('Distribuição de Riscos por Estado')
    ax1.grid(True, alpha=0.3, axis='y')
    
    # Boxplot de população
    ax2 = axes[1]
    dados_pop = [[m[2]/1000 for m in MUNICIPIOS[e]] for e in ['SC', 'PR', 'RS']]
    bp2 = ax2.boxplot(dados_pop, labels=['SC', 'PR', 'RS'], patch_artist=True)
    for patch, cor in zip(bp2['boxes'], CORES_ESTADOS.values()):
        patch.set_facecolor(cor)
        patch.set_alpha(0.7)
    ax2.set_ylabel('População (milhares)')
    ax2.set_title('Distribuição de População por Estado')
    ax2.grid(True, alpha=0.3, axis='y')
    
    plt.suptitle('Análise Estatística por Estado', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(diretorio_saida, '27_boxplot_estados.png'), dpi=150)
    plt.close()
    print("[OK] 27_boxplot_estados.png")

def grafico_28_treemap_municipios(diretorio_saida: str = 'graficos'):
    """Gráfico 28: Treemap de municípios por população exposta"""
    os.makedirs(diretorio_saida, exist_ok=True)
    
    fig, ax = plt.subplots(figsize=(16, 10))
    
    # Calcular áreas proporcionais
    todos = []
    for estado in MUNICIPIOS:
        for nome, risco, pop, bacia in MUNICIPIOS[estado]:
            expostos = pop * risco
            todos.append((nome, estado, expostos))
    
    todos.sort(key=lambda x: x[2], reverse=True)
    
    # Desenhar retângulos manualmente (simplificado)
    n = len(todos)
    cols = 6
    rows = (n + cols - 1) // cols
    
    for i, (nome, estado, expostos) in enumerate(todos):
        row = i // cols
        col = i % cols
        
        cor = CORES_ESTADOS[estado]
        rect = plt.Rectangle((col, rows - row - 1), 0.9, 0.9, 
                             facecolor=cor, edgecolor='black', linewidth=1, alpha=0.7)
        ax.add_patch(rect)
        ax.text(col + 0.45, rows - row - 0.5, f'{nome}\n{expostos/1000:.0f}k', 
               ha='center', va='center', fontsize=8, fontweight='bold')
    
    ax.set_xlim(-0.1, cols)
    ax.set_ylim(-0.1, rows)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title('Municípios por População Exposta (ordenado)', fontsize=14, fontweight='bold')
    
    patches = [mpatches.Patch(color=c, label=e) for e, c in CORES_ESTADOS.items()]
    ax.legend(handles=patches, loc='lower right')
    
    plt.tight_layout()
    plt.savefig(os.path.join(diretorio_saida, '28_treemap_municipios.png'), dpi=150)
    plt.close()
    print("[OK] 28_treemap_municipios.png")

def grafico_29_alertas_por_ano(diretorio_saida: str = 'graficos'):
    """Gráfico 29: Níveis de alerta por ano"""
    os.makedirs(diretorio_saida, exist_ok=True)
    
    fig, ax = plt.subplots(figsize=(16, 8))
    
    anos = list(range(2026, 2051))
    alertas = {'NORMAL': [], 'ATENCAO': [], 'ALERTA': [], 'EMERGENCIA': []}
    cores_alerta = {'NORMAL': '#27ae60', 'ATENCAO': '#f1c40f', 'ALERTA': '#e67e22', 'EMERGENCIA': '#e74c3c'}
    
    for ano in anos:
        contagem = {k: 0 for k in alertas}
        for estado in MUNICIPIOS:
            for nome, risco, pop, bacia in MUNICIPIOS[estado]:
                prob = min(0.99, risco * (1 + 0.02 * (ano - 2026)))
                if prob < 0.3:
                    contagem['NORMAL'] += 1
                elif prob < 0.5:
                    contagem['ATENCAO'] += 1
                elif prob < 0.7:
                    contagem['ALERTA'] += 1
                else:
                    contagem['EMERGENCIA'] += 1
        
        for k in alertas:
            alertas[k].append(contagem[k])
    
    bottom = np.zeros(len(anos))
    for nivel, cor in cores_alerta.items():
        ax.bar(anos, alertas[nivel], bottom=bottom, label=nivel, color=cor, edgecolor='white', linewidth=0.5)
        bottom += np.array(alertas[nivel])
    
    ax.set_xlabel('Ano')
    ax.set_ylabel('Número de Municípios')
    ax.set_title('Evolução dos Níveis de Alerta dos Municípios (2026-2050)', fontsize=14, fontweight='bold')
    ax.legend(loc='upper left')
    ax.set_xlim(2025.5, 2050.5)
    
    plt.tight_layout()
    plt.savefig(os.path.join(diretorio_saida, '29_alertas_por_ano.png'), dpi=150)
    plt.close()
    print("[OK] 29_alertas_por_ano.png")

def grafico_30_sumario_final(diretorio_saida: str = 'graficos'):
    """Gráfico 30: Sumário visual do modelo"""
    os.makedirs(diretorio_saida, exist_ok=True)
    
    fig = plt.figure(figsize=(18, 12))
    
    # Subplot 1: Info geral
    ax1 = fig.add_subplot(2, 3, 1)
    info = ['50 Módulos', '30 Municípios', '3 Estados', '25 Anos', '750 Projeções']
    y_pos = range(len(info))
    ax1.barh(y_pos, [50, 30, 3, 25, 750], color=['#3498db', '#2ecc71', '#e74c3c', '#9b59b6', '#f39c12'], 
            edgecolor='black')
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(info)
    ax1.set_title('Estatísticas do Modelo', fontweight='bold')
    ax1.set_xscale('log')
    
    # Subplot 2: População por estado
    ax2 = fig.add_subplot(2, 3, 2)
    pops = {e: sum([m[2] for m in MUNICIPIOS[e]])/1e6 for e in ['SC', 'PR', 'RS']}
    ax2.bar(pops.keys(), pops.values(), color=[CORES_ESTADOS[e] for e in pops.keys()], edgecolor='black')
    ax2.set_ylabel('População (milhões)')
    ax2.set_title('População Analisada', fontweight='bold')
    
    # Subplot 3: Risco médio
    ax3 = fig.add_subplot(2, 3, 3)
    riscos_med = {e: np.mean([m[1] for m in MUNICIPIOS[e]]) for e in ['SC', 'PR', 'RS']}
    ax3.bar(riscos_med.keys(), riscos_med.values(), color=[CORES_ESTADOS[e] for e in riscos_med.keys()], edgecolor='black')
    ax3.set_ylabel('Risco Médio')
    ax3.set_title('Risco Médio por Estado', fontweight='bold')
    ax3.set_ylim(0, 1)
    
    # Subplot 4: Projeção temporal
    ax4 = fig.add_subplot(2, 3, 4)
    anos = list(range(2026, 2051))
    for estado, cor in CORES_ESTADOS.items():
        risco_med = np.mean([m[1] for m in MUNICIPIOS[estado]])
        probs = [min(0.99, risco_med * (1 + 0.02 * (ano - 2026))) for ano in anos]
        ax4.plot(anos, probs, color=cor, linewidth=2, label=estado)
    ax4.set_xlabel('Ano')
    ax4.set_ylabel('Probabilidade')
    ax4.set_title('Evolução do Risco Médio', fontweight='bold')
    ax4.legend()
    ax4.set_ylim(0, 1)
    
    # Subplot 5: Top 5 críticos
    ax5 = fig.add_subplot(2, 3, 5)
    todos_mun = []
    for e in MUNICIPIOS:
        for m in MUNICIPIOS[e]:
            todos_mun.append((m[0], m[1], e))
    todos_mun.sort(key=lambda x: x[1], reverse=True)
    top5 = todos_mun[:5]
    
    cores_top = [CORES_ESTADOS[m[2]] for m in top5]
    ax5.barh(range(5), [m[1] for m in top5], color=cores_top, edgecolor='black')
    ax5.set_yticks(range(5))
    ax5.set_yticklabels([f"{m[0]} ({m[2]})" for m in top5])
    ax5.set_xlabel('Risco')
    ax5.set_title('Top 5 Municípios Mais Vulneráveis', fontweight='bold')
    ax5.set_xlim(0, 1)
    
    # Subplot 6: Legenda
    ax6 = fig.add_subplot(2, 3, 6)
    ax6.text(0.5, 0.7, 'MODELO DE PREVISÃO', fontsize=16, ha='center', fontweight='bold')
    ax6.text(0.5, 0.55, 'DE ENCHENTES', fontsize=16, ha='center', fontweight='bold')
    ax6.text(0.5, 0.35, 'Sul do Brasil', fontsize=14, ha='center')
    ax6.text(0.5, 0.2, 'SC • PR • RS', fontsize=12, ha='center')
    ax6.text(0.5, 0.05, 'Autor: Luiz Tiago Wilcke', fontsize=10, ha='center', style='italic')
    ax6.axis('off')
    
    plt.suptitle('Sumário do Modelo de Previsão de Enchentes', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(diretorio_saida, '30_sumario_modelo.png'), dpi=150)
    plt.close()
    print("[OK] 30_sumario_modelo.png")

def gerar_graficos_adicionais(diretorio_saida: str = 'graficos'):
    """Gera todos os gráficos adicionais de municípios"""
    os.makedirs(diretorio_saida, exist_ok=True)
    
    print("=" * 60)
    print("GERANDO 15 GRÁFICOS ADICIONAIS DE MUNICÍPIOS")
    print("=" * 60)
    
    grafico_16_mapa_calor_municipios(diretorio_saida)
    grafico_17_timeline_critica(diretorio_saida)
    grafico_18_populacao_exposta(diretorio_saida)
    grafico_19_danos_economicos(diretorio_saida)
    grafico_20_ranking_vulnerabilidade(diretorio_saida)
    grafico_21_bacias_comparativo(diretorio_saida)
    grafico_22_previsao_detalhada_sc(diretorio_saida)
    grafico_23_previsao_detalhada_pr(diretorio_saida)
    grafico_24_previsao_detalhada_rs(diretorio_saida)
    grafico_25_frequencia_eventos(diretorio_saida)
    grafico_26_scatter_pop_risco(diretorio_saida)
    grafico_27_boxplot_estados(diretorio_saida)
    grafico_28_treemap_municipios(diretorio_saida)
    grafico_29_alertas_por_ano(diretorio_saida)
    grafico_30_sumario_final(diretorio_saida)
    
    print("\n" + "=" * 60)
    print(f"15 GRÁFICOS ADICIONAIS GERADOS EM: {diretorio_saida}/")
    print("=" * 60)

if __name__ == "__main__":
    gerar_graficos_adicionais()
