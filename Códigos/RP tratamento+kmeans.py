import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA


# Função para CSV corrompido
def ler_csv_seguro(caminho_arquivo):
    """
    Lê o CSV forçando o uso do motor Python e definindo o separador como ponto e vírgula (;).
    Se encontrar uma linha corrompida, ele ignora-a e continua.
    """
    try:
        # Adicionado o sep=';' aqui!
        return pd.read_csv(caminho_arquivo, encoding='latin1', sep=';', engine='python', on_bad_lines='skip')
    except Exception as e:
        print(f"Erro fatal ao tentar ler {caminho_arquivo}: {e}")
        return None
    
# PASSO 1: Carregar as bases
print("A carregar os ficheiros com proteção contra erros...")

df_escolas = ler_csv_seguro("Dado RP(Análise - Tabela da lista das e).csv")
df_ideb_ai = ler_csv_seguro("Dado RP(Anos Iniciais - IDEB).csv")
df_ideb_af = ler_csv_seguro("Dado RP(Anos Finais - IDEB).csv")
df_ideb_em = ler_csv_seguro("Dado RP(Ensino Médio - IDEB).csv")
df_relacao = ler_csv_seguro("Dado RP(Relação IDEB-INEP (Municípios)).csv")

print("Ficheiros carregados com sucesso! A iniciar a limpeza...")

# PASSO 2: Limpa as virgulas
def limpar_numeros(df, colunas):
    if df is not None:
        for col in colunas:
            if col in df.columns:
                # Troca vírgula por ponto
                df[col] = df[col].astype(str).str.replace(',', '.').replace('nan', np.nan).astype(float)
    return df

colunas_limpar = ['ideb', 'fluxo', 'aprendizado', 'nota_mt', 'nota_lp']
df_ideb_ai = limpar_numeros(df_ideb_ai, colunas_limpar)
df_ideb_af = limpar_numeros(df_ideb_af, colunas_limpar)
df_ideb_em = limpar_numeros(df_ideb_em, colunas_limpar)

# PASSO 3: Agrupamento por municipio
print("A agrupar dados por município...")

# Média do IDEB por etapa
ai_agrupado = df_ideb_ai.groupby('ibge_id')['ideb'].mean().reset_index().rename(columns={'ideb': 'ideb_ai'})
af_agrupado = df_ideb_af.groupby('ibge_id')['ideb'].mean().reset_index().rename(columns={'ideb': 'ideb_af'})
em_agrupado = df_ideb_em.groupby('ibge_id')['ideb'].mean().reset_index().rename(columns={'ideb': 'ideb_em'})

# Prepara e agrupa os dados das Escolas
df_escolas['Eh_Rural'] = (df_escolas['Localização'] == 'Rural').astype(int)

escolas_agrupado = df_escolas.groupby('Município').agg(
    Total_Escolas=('Código INEP', 'count'),
    Total_Rurais=('Eh_Rural', 'sum')
).reset_index()

# Percentagem de escolas rurais no município
escolas_agrupado['Perc_Rurais'] = (escolas_agrupado['Total_Rurais'] / escolas_agrupado['Total_Escolas']) * 100
escolas_agrupado = escolas_agrupado.drop(columns=['Total_Rurais'])

# PASSO 4: Cruzamento dos dados
print("A cruzar as bases de dados...")

# Garantir maiúsculas para não falhar no cruzamento dos nomes
df_relacao['Nome_Município_Upper'] = df_relacao['Nome_Município'].str.upper().str.strip()
escolas_agrupado['Município_Upper'] = escolas_agrupado['Município'].str.upper().str.strip()

# Juntar tabelas
df_final = pd.merge(escolas_agrupado, df_relacao, left_on='Município_Upper', right_on='Nome_Município_Upper', how='inner')
df_final = pd.merge(df_final, ai_agrupado, left_on='Código Município Completo', right_on='ibge_id', how='left')
df_final = pd.merge(df_final, af_agrupado, left_on='Código Município Completo', right_on='ibge_id', how='left')
df_final = pd.merge(df_final, em_agrupado, left_on='Código Município Completo', right_on='ibge_id', how='left')

# PASSO 5: Preparação matematica e K-means
print("A rodar o K-Means e a gerar o gráfico...")

colunas_para_modelo = ['Total_Escolas', 'Perc_Rurais', 'ideb_ai', 'ideb_af', 'ideb_em']

# Preencher municípios que não tenham notas com a média do estado (evita falhas no K-Means)
df_modelo = df_final[colunas_para_modelo].copy()
df_modelo = df_modelo.fillna(df_modelo.mean()) 

# Padronizar as escalas
scaler = StandardScaler()
X_normalizado = scaler.fit_transform(df_modelo)

# Aplicar o K-Means
kmeans = KMeans(n_clusters=4, random_state=42)
df_final['Cluster'] = kmeans.fit_predict(X_normalizado)

# PASSO 6: Visualização dos graficos
pca = PCA(n_components=2)
componentes_principais = pca.fit_transform(X_normalizado)

# Guardar as coordenadas
df_final['Eixo_X'] = componentes_principais[:, 0]
df_final['Eixo_Y'] = componentes_principais[:, 1]

# Desenhar o gráfico
import matplotlib.pyplot as plt
import seaborn as sns

plt.figure(figsize=(10, 7))
sns.scatterplot(
    x='Eixo_X', 
    y='Eixo_Y',
    hue='Cluster', # A cor de cada ponto será baseada no seu Cluster
    palette='viridis',
    data=df_final,
    s=100, # Tamanho das bolinhas
    alpha=0.8 # Transparência
)

# Colocar um pequeno texto no gráfico
cidades_destaque = ['JOÃO PESSOA', 'CAMPINA GRANDE']
for cidade in cidades_destaque:
    try:
        dados_cidade = df_final[df_final['Nome_Município_Upper'] == cidade].iloc[0]
        plt.text(dados_cidade['Eixo_X'] + 0.1, dados_cidade['Eixo_Y'], cidade, fontsize=9, weight='bold')
    except:
        pass

plt.title('Agrupamento dos Municípios da Paraíba (K-Means 4 Clusters)', fontsize=14)
plt.xlabel('Componente Principal 1 (Infraestrutura/Dimensão)', fontsize=12)
plt.ylabel('Componente Principal 2 (Qualidade/IDEB)', fontsize=12)
plt.grid(True, linestyle='--', alpha=0.5)
plt.legend(title='Grupo (Cluster)')

# Guardar o gráfico como imagem 
plt.savefig("Grafico_Clusters_Paraiba.png", dpi=300, bbox_inches='tight')
print("O gráfico dos clusters foi gerado e salvo como 'Grafico_Clusters_Paraiba.png'.")

# Exibir o gráfico na tela
plt.show()

# Salva em CSV
df_salvar = df_final.drop(columns=['Eixo_X', 'Eixo_Y'])

ficheiro_saida = "Resultado_KMeans_Municipios_Paraiba.csv"
df_salvar.to_csv(ficheiro_saida, index=False, encoding='utf-8-sig', sep=';', decimal=',')

print("\n--- PROCESSO CONCLUÍDO ---")
print(f"Os dados foram guardados em: {ficheiro_saida}")
print("\nPrimeiras linhas dos resultados:")
print(df_final[['Nome_Município', 'Total_Escolas', 'ideb_ai', 'Cluster']].head())
