import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

# 1. Carregar os dados que já foram agrupados
df = pd.read_csv("Resultado_KMeans_Municipios_Paraiba.csv", sep=';', decimal=',', encoding='utf-8-sig')

# Selecionar as 5 colunas matemáticas e preencher vazios com a média
colunas = ['Total_Escolas', 'Perc_Rurais', 'ideb_ai', 'ideb_af', 'ideb_em']
X = df[colunas].fillna(df[colunas].mean())

# 2. Padronizar as escalas
X_norm = StandardScaler().fit_transform(X)

# 3. Reduzir as dimensões para 2 
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_norm)

# 4. Simula o inicio
kmeans_inicio = KMeans(n_clusters=4, init='random', n_init=1, max_iter=1, random_state=42)
labels_inicio = kmeans_inicio.fit_predict(X_norm)

# Transformar os centroides
centroides_inicio_2d = pca.transform(kmeans_inicio.cluster_centers_)


# 5. Simula o final
kmeans_final = KMeans(n_clusters=4, init='k-means++', n_init=10, max_iter=300, random_state=42)
labels_final = kmeans_final.fit_predict(X_norm)

# Transformar os centroides
centroides_final_2d = pca.transform(kmeans_final.cluster_centers_)


# 6. Desenha o grafico
sns.set_theme(style="whitegrid")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))

# Lado Esquerdo: Inicio
# Desenha os pontos dos municípios
sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue=labels_inicio, palette='viridis', alpha=0.4, ax=ax1, legend=False)
# Desenha os centroides
ax1.scatter(centroides_inicio_2d[:, 0], centroides_inicio_2d[:, 1], c='red', s=250, marker='X', edgecolor='black', linewidth=2, label='Centroides Iniciais')
ax1.set_title('Início: Pontos e Centroides Aleatórios (Iteração 1)', fontsize=14, weight='bold')
ax1.set_xlabel('Componente Principal 1 (Infraestrutura)')
ax1.set_ylabel('Componente Principal 2 (Qualidade/IDEB)')
ax1.legend()

# Lado Direito: Final
# Desenha os pontos dos municípios
sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue=labels_final, palette='viridis', alpha=0.9, ax=ax2, legend=False)
# Desenha os centroides
ax2.scatter(centroides_final_2d[:, 0], centroides_final_2d[:, 1], c='red', s=250, marker='X', edgecolor='black', linewidth=2, label='Centroides Finais')
ax2.set_title('Final: Clusters Formados e Centroides Convergidos', fontsize=14, weight='bold')
ax2.set_xlabel('Componente Principal 1 (Infraestrutura)')
ax2.set_ylabel('Componente Principal 2 (Qualidade/IDEB)')
ax2.legend()

plt.suptitle('Comparação: Início e Fim do Algoritmo K-Means na Paraíba', fontsize=18, weight='bold', y=1.05)
plt.tight_layout()

# Guardar imagem
plt.savefig("KMeans_Inicio_Fim_Paraiba.png", dpi=300, bbox_inches='tight')
plt.show()

print("\nGráfico 'KMeans_Inicio_Fim_Paraiba.png' gerado e guardado com sucesso!")
