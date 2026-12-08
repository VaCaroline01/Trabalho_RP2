import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# Carrega dados
df = pd.read_csv("Resultado_KMeans_Municipios_Paraiba.csv", sep=';', decimal=',', encoding='utf-8-sig')
colunas = ['Total_Escolas', 'Perc_Rurais', 'ideb_ai', 'ideb_af', 'ideb_em']
X = df[colunas].fillna(df[colunas].mean())

# Padroniza
X_norm = StandardScaler().fit_transform(X)

# Calcular Cotovelo e Silhueta
wcss, silhuetas = [], []
intervalo_k = range(2, 11)

for k in intervalo_k:
    kmeans = KMeans(n_clusters=k, random_state=42)
    labels = kmeans.fit_predict(X_norm)
    wcss.append(kmeans.inertia_)
    silhuetas.append(silhouette_score(X_norm, labels))

# Desenha os Gráficos
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# Gráfico 1: Cotovelo (WCSS)
ax1.plot(intervalo_k, wcss, marker='o', color='blue')
ax1.set_title('Método do Cotovelo (Elbow Method)')
ax1.set_xlabel('Número de Clusters (K)')
ax1.set_ylabel('Inércia (WCSS)')

# Gráfico 2: Silhueta
ax2.plot(intervalo_k, silhuetas, marker='s', color='green')
ax2.set_title('Coeficiente de Silhueta')
ax2.set_xlabel('Número de Clusters (K)')
ax2.set_ylabel('Score de Silhueta')

plt.tight_layout()
plt.show()
