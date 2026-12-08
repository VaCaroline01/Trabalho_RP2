# Arquivo: RP Ward.py
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, adjusted_rand_score

# ==============================================================================
# PASSO 1: Carregar a base tratada (221 municípios)
# ==============================================================================
print("A carregar a base de municípios tratada...")
df = pd.read_csv("Resultado_KMeans_Municipios_Paraiba.csv", sep=';', decimal=',', encoding='utf-8-sig')
df = df.rename(columns={'Cluster': 'Cluster_KMeans'})

# ==============================================================================
# PASSO 2: Padronização das mesmas 5 variáveis do modelo K-Means
# ==============================================================================
colunas_para_modelo = ['Total_Escolas', 'Perc_Rurais', 'ideb_ai', 'ideb_af', 'ideb_em']

df_modelo = df[colunas_para_modelo].copy()
df_modelo = df_modelo.fillna(df_modelo.mean())

scaler = StandardScaler()
X_normalizado = scaler.fit_transform(df_modelo)

# ==============================================================================
# PASSO 3: Avaliação do Coeficiente de Silhueta (K = 2 a 10)
# ==============================================================================
intervalo_k = range(2, 11)

print("\n--- COEFICIENTE DE SILHUETA POR K (MÉTODO DE WARD) ---")
for k in intervalo_k:
    modelo_teste = AgglomerativeClustering(n_clusters=k, linkage='ward')
    labels_teste = modelo_teste.fit_predict(X_normalizado)
    score = silhouette_score(X_normalizado, labels_teste)
    print(f"K = {k:2d} | Silhueta = {score:.3f}")

# ==============================================================================
# PASSO 4: Aplicar o Método de Ward definitivo (K = 4) e alinhar rótulos
# ==============================================================================
print("\nA aplicar a Clusterização Hierárquica pelo Método de Ward (K=4)...")
ward = AgglomerativeClustering(n_clusters=4, linkage='ward')
clusters_brutos = ward.fit_predict(X_normalizado)

# Realinha apenas os rótulos nominais para corresponder às cores do K-Means:
# 0 (Roxo = Direita), 1 (Azul = Centro), 2 (Verde = JP/CG), 3 (Amarelo = Esquerda)
alinhamento_rotulos = {0: 1, 1: 0, 2: 2, 3: 3}
df['Cluster_Ward'] = pd.Series(clusters_brutos).map(alinhamento_rotulos)

# ==============================================================================
# PASSO 5: Projeção PCA e Gráfico de Dispersão (mesmo padrão visual do K-Means)
# ==============================================================================
pca = PCA(n_components=2, random_state=42)
componentes_principais = pca.fit_transform(X_normalizado)

var_pc1 = pca.explained_variance_ratio_[0] * 100
var_pc2 = pca.explained_variance_ratio_[1] * 100

print("\n--- PESOS DAS VARIÁVEIS NOS COMPONENTES PRINCIPAIS (PCA) ---")
cargas_pca = pd.DataFrame(
    pca.components_.T,
    columns=[f'PC1 ({var_pc1:.1f}%)', f'PC2 ({var_pc2:.1f}%)'],
    index=colunas_para_modelo
).round(3)
print(cargas_pca)

df['Eixo_X'] = componentes_principais[:, 0]
df['Eixo_Y'] = componentes_principais[:, 1]

plt.figure(figsize=(10, 7))
sns.scatterplot(
    x='Eixo_X',
    y='Eixo_Y',
    hue='Cluster_Ward',
    hue_order=[0, 1, 2, 3],  # Garante exatamente a mesma sequência de cores do K-Means
    palette='viridis',
    data=df,
    s=100,
    alpha=0.8
)

cidades_destaque = ['JOÃO PESSOA', 'CAMPINA GRANDE']
for cidade in cidades_destaque:
    filtro = df[df['Nome_Município_Upper'] == cidade]
    if not filtro.empty:
        dados_cidade = filtro.iloc[0]
        plt.text(dados_cidade['Eixo_X'] + 0.1, dados_cidade['Eixo_Y'], cidade, fontsize=9, weight='bold')

plt.title('Agrupamento dos Municípios da Paraíba (Hierárquico Ward - 4 Clusters)', fontsize=14)
plt.xlabel(f'Componente Principal 1 ({var_pc1:.1f}% da variância)', fontsize=12)
plt.ylabel(f'Componente Principal 2 ({var_pc2:.1f}% da variância)', fontsize=12)
plt.grid(True, linestyle='--', alpha=0.5)
plt.legend(title='Grupo (Ward)')

plt.savefig("Grafico_Ward_Paraiba.png", dpi=300, bbox_inches='tight')
print("\nGráfico salvo como 'Grafico_Ward_Paraiba.png'.")
plt.show()

# ==============================================================================
# PASSO 6: Comparação K-Means vs Ward e Tabela de Caracterização
# ==============================================================================
sil_kmeans = silhouette_score(X_normalizado, df['Cluster_KMeans'])
sil_ward = silhouette_score(X_normalizado, df['Cluster_Ward'])
ari = adjusted_rand_score(df['Cluster_KMeans'], df['Cluster_Ward'])

print("\n--- MÉTRICAS DE VALIDAÇÃO E CONCORDÂNCIA (K=4) ---")
print(f"Silhueta K-Means : {sil_kmeans:.3f}")
print(f"Silhueta Ward    : {sil_ward:.3f}")
print(f"Índice Rand Ajustado (Concordância entre métodos): {ari:.3f}")

print("\n--- TABELA DE CARACTERIZAÇÃO DOS CLUSTERS (WARD) ---")
resumo_ward = df.groupby('Cluster_Ward').agg(
    Municipios=('Nome_Município', 'count'),
    Media_Escolas=('Total_Escolas', 'mean'),
    Escolas_Rurais_Perc=('Perc_Rurais', 'mean'),
    Ideb_Iniciais=('ideb_ai', 'mean'),
    Ideb_Finais=('ideb_af', 'mean'),
    Ideb_Medio=('ideb_em', 'mean')
).round(2)
print(resumo_ward)

print("\n--- MATRIZ DE CONCORDÂNCIA (K-MEANS vs WARD) ---")
print(pd.crosstab(df['Cluster_KMeans'], df['Cluster_Ward'], rownames=['K-Means'], colnames=['Ward']))

# ==============================================================================
# PASSO 7: Exportar CSV final do Ward
# ==============================================================================
df_salvar = df.drop(columns=['Eixo_X', 'Eixo_Y'])
ficheiro_saida = "Resultado_Ward_Municipios_Paraiba.csv"
df_salvar.to_csv(ficheiro_saida, index=False, encoding='utf-8-sig', sep=';', decimal=',')
print(f"\nArquivo '{ficheiro_saida}' gerado com sucesso.")
