# Arquivo: dendograma.py
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from scipy.cluster.hierarchy import dendrogram, linkage

# ==============================================================================
# PASSO 1: Carregar e padronizar os dados
# ==============================================================================
print("A carregar a base de municípios tratada...")
df = pd.read_csv("Resultado_KMeans_Municipios_Paraiba.csv", sep=';', decimal=',', encoding='utf-8-sig')
colunas_para_modelo = ['Total_Escolas', 'Perc_Rurais', 'ideb_ai', 'ideb_af', 'ideb_em']

X = df[colunas_para_modelo].fillna(df[colunas_para_modelo].mean())
X_norm = StandardScaler().fit_transform(X)

# ==============================================================================
# PASSO 2: Calcular a matriz de ligação (Ward) e rastrear municípios por etapa
# ==============================================================================
print("A calcular a matriz de ligação de Ward e a mapear cada etapa...")
Z = linkage(X_norm, method='ward')

n = len(df)
nomes_municipios = df['Nome_Município'].tolist()

# Dicionário com a lista exata de municípios presentes em cada nó da árvore
nos_municipios = {i: [nomes_municipios[i]] for i in range(n)}
historico_etapas = []

for passo, row in enumerate(Z):
    no_esquerda = int(row[0])
    no_direita = int(row[1])
    distancia = row[2]
    total_cidades = int(row[3])
    novo_no = n + passo

    cidades_esq = nos_municipios[no_esquerda]
    cidades_dir = nos_municipios[no_direita]
    nos_municipios[novo_no] = cidades_esq + cidades_dir

    historico_etapas.append({
        'Etapa_Fusao': passo + 1,
        'Clusters_Restantes': n - (passo + 1),
        'Distancia_Ward': round(distancia, 4),
        'Total_Municipios_Unidos': total_cidades,
        'Qtd_Ramo_A': len(cidades_esq),
        'Municipios_Ramo_A': ', '.join(sorted(cidades_esq)),
        'Qtd_Ramo_B': len(cidades_dir),
        'Municipios_Ramo_B': ', '.join(sorted(cidades_dir))
    })

df_etapas = pd.DataFrame(historico_etapas)
df_etapas.to_csv("Etapas_Fusao_Dendrograma_Ward.csv", index=False, encoding='utf-8-sig', sep=';', decimal=',')
print("Planilha com todas as 220 etapas salva em 'Etapas_Fusao_Dendrograma_Ward.csv'.")

print("\n--- ÚLTIMAS 10 ETAPAS DE FUSÃO DO DENDROGRAMA ---")
for _, linha in df_etapas.tail(10).iterrows():
    amostra_a = ', '.join(linha['Municipios_Ramo_A'].split(', ')[:3])
    amostra_b = ', '.join(linha['Municipios_Ramo_B'].split(', ')[:3])
    if linha['Qtd_Ramo_A'] > 3:
        amostra_a += "..."
    if linha['Qtd_Ramo_B'] > 3:
        amostra_b += "..."

    print(
        f"Etapa {linha['Etapa_Fusao']:3d} (Restam {linha['Clusters_Restantes']:2d} grupos | Dist: {linha['Distancia_Ward']:6.2f}): "
        f"[{linha['Qtd_Ramo_A']} cid: {amostra_a}] + [{linha['Qtd_Ramo_B']} cid: {amostra_b}]"
    )

# ==============================================================================
# PASSO 3: Gráfico 1 - Dendrograma Resumido (Ideal para inserir no Artigo)
# ==============================================================================
altura_corte_4 = (Z[-4, 2] + Z[-3, 2]) / 2

def rotulo_ramo_resumido(id_no):
    cidades = nos_municipios[id_no]
    qtd = len(cidades)
    if qtd == 1:
        return f"{cidades[0]} (1)"
    elif qtd == 2:
        return f"{cidades[0]}, {cidades[1]} (2)"
    else:
        return f"{cidades[0]}, {cidades[1]}... ({qtd})"

plt.figure(figsize=(16, 7))
dendrogram(
    Z,
    truncate_mode='lastp',
    p=25,
    leaf_label_func=rotulo_ramo_resumido,
    leaf_rotation=90.,
    leaf_font_size=9.,
    color_threshold=altura_corte_4
)
plt.title('Dendrograma Resumido - Clusterização Hierárquica (Método de Ward)', fontsize=14, weight='bold')
plt.xlabel('Ramos e Municípios Representativos (total de cidades entre parênteses)', fontsize=11)
plt.ylabel('Distância Euclidiana (Incremento de Variância)', fontsize=11)
plt.axhline(
    y=altura_corte_4,
    color='red',
    linestyle='--',
    linewidth=1.5,
    label=f'Corte para 4 Clusters (Distância = {altura_corte_4:.2f})'
)
plt.legend()
plt.grid(axis='y', linestyle='--', alpha=0.5)

plt.savefig("Dendrograma_Ward_Resumo.png", dpi=300, bbox_inches='tight')
print("\nDendrograma resumido salvo em 'Dendrograma_Ward_Resumo.png'.")
plt.show()

# ==============================================================================
# PASSO 4: Gráfico 2 - Dendrograma Completo Horizontal (Todos os 221 municípios)
# ==============================================================================
plt.figure(figsize=(15, 42))
dendrogram(
    Z,
    labels=nomes_municipios,
    orientation='right',
    leaf_font_size=8.5,
    color_threshold=altura_corte_4
)
plt.title('Dendrograma Completo - Todos os Municípios da Paraíba (Método de Ward)', fontsize=15, weight='bold')
plt.xlabel('Distância Euclidiana (Incremento de Variância)', fontsize=12)
plt.ylabel('Municípios da Paraíba', fontsize=12)
plt.axvline(
    x=altura_corte_4,
    color='red',
    linestyle='--',
    linewidth=1.5,
    label=f'Corte para 4 Clusters (Distância = {altura_corte_4:.2f})'
)
plt.legend(loc='lower right')
plt.grid(axis='x', linestyle='--', alpha=0.5)

plt.savefig("Dendrograma_Ward_Completo_Municipios.png", dpi=300, bbox_inches='tight')
plt.close()
print("Dendrograma completo com os 221 municípios salvo em 'Dendrograma_Ward_Completo_Municipios.png'.")
