import kagglehub
import pandas as pd
import os
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
import matplotlib.pyplot as plt
import graphviz

# ---------------------------------
# 1. Carregamento dos Dados
# ---------------------------------
print("Baixando e carregando o dataset...")
path = kagglehub.dataset_download("fatemehmohammadinia/heart-attack-dataset-tarik-a-rashid")
csv_file = [f for f in os.listdir(path) if f.endswith(".csv")][0]
csv_file = os.path.join(path, csv_file)

# Carrega o dataset, especificando que '?' representa dados faltantes (NaN)
df_original = pd.read_csv(csv_file, na_values='?')
print("Dataset carregado com sucesso.")

# ---------------------------------
# 2. Análise Exploratória e Limpeza
# ---------------------------------
print("\n" + "="*50)
print("ANÁLISE EXPLORATÓRIA E LIMPEZA DOS DADOS")
print("="*50)

# --- (NOVO) Verificação de Dados Faltantes ANTES da Limpeza ---
print("\n1. Verificando dados faltantes no dataset original:")
print(df_original.isnull().sum())
print(f"\nTotal de linhas no dataset original: {len(df_original)}")

# --- Remoção de Linhas com Dados Faltantes ---
df = df_original.dropna()
print("\n2. Removendo linhas com dados faltantes...")
print(f"Total de linhas após a remoção: {len(df)}")

# --- (NOVO) Confirmação da Limpeza ---
print("\n3. Verificando dados faltantes APÓS a limpeza (deve ser zero):")
print(df.isnull().sum())

# ---------------------------------
# 3. Preparação dos Dados para o Modelo
# ---------------------------------
print("\n4. Preparando os dados para o treinamento...")
df.rename(columns={'class': 'Result'}, inplace=True)
df["Result"] = df["Result"].map({"negative": 0, "positive": 1})
df["Gender"] = df["Gender"].map({"Female": 0, "Male": 1})

X = df.drop("Result", axis=1)
y = df["Result"]
print("Dados prontos.")

# ---------------------------------
# 4. Treinamento do Modelo
# ---------------------------------
print("\n" + "="*50)
print("TREINAMENTO DO MODELO")
print("="*50)
acuracias = []
modelo_final = None
print("Iniciando 30 execuções de treino e teste...")
for i in range(30):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=i
    )
    modelo = DecisionTreeClassifier(max_depth=5, random_state=i, criterion='entropy')
    modelo.fit(X_train, y_train)
    y_pred = modelo.predict(X_test)
    acuracias.append(accuracy_score(y_test, y_pred))
    if i == 29:
        modelo_final = modelo
print("Treinamento concluído.")

# ---------------------------------
# 5. Análise de Resultados
# ---------------------------------
print("\n" + "="*50)
print("ANÁLISE DE RESULTADOS")
print("="*50)
media = sum(acuracias) / len(acuracias)
print(f"\nAcurácia Média nas 30 execuções: {media:.2%}")

caracteristicas_names_pt = [
    "Idade", "Sexo", "Frequência Cardíaca", "Pressão Sistólica",
    "Pressão Diastólica", "Açúcar no Sangue", "CK-MB", "Troponina"
]
rotulo_name_pt = ["Risco Baixo", "Risco Alto"]

print("\n--- Regras da Árvore de Decisão (formato IF-THEN) ---")
regras_texto = export_text(modelo_final, feature_names=caracteristicas_names_pt)
print(regras_texto)

# ---------------------------------
# 6. Geração dos Gráficos
# ---------------------------------
print("\n" + "="*50)
print("GERAÇÃO DOS GRÁFICOS")
print("="*50)

# Gráfico com Matplotlib
print("Gerando visualização com Matplotlib...")
plt.figure(figsize=(25, 15))
plot_tree(
    modelo_final, feature_names=caracteristicas_names_pt, class_names=rotulo_name_pt,
    filled=True, rounded=True, fontsize=10, precision=2
)
plt.title("Árvore de Decisão (max_depth=5)", fontsize=16)
plt.savefig("arvore_decisao_matplotlib.png")
plt.show()
print("-> Gráfico salvo como 'arvore_decisao_matplotlib.png'")

# Gráfico com Graphviz
print("\nGerando visualização com Graphviz (alta qualidade)...")
dot_data = export_graphviz(
    modelo_final, out_file=None, feature_names=caracteristicas_names_pt,
    class_names=rotulo_name_pt, filled=True, rounded=True, special_characters=True, precision=2
)
graph = graphviz.Source(dot_data)
graph.render("arvore_decisao_alta_qualidade", format='png', cleanup=True)
graph.render("arvore_decisao_alta_qualidade", format='pdf', cleanup=True)
print("-> Gráficos salvos como 'arvore_decisao_alta_qualidade.png' e '.pdf'")

print("\nScript concluído com sucesso!")
