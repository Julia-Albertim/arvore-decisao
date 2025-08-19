import kagglehub
import pandas as pd
import os
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
import matplotlib.pyplot as plt

# ----------------------
# 1️⃣ Baixa o dataset
# ----------------------
path = kagglehub.dataset_download("fatemehmohammadinia/heart-attack-dataset-tarik-a-rashid")
print("Caminho dos arquivos do dataset:", path)
print("Arquivos no dataset:", os.listdir(path))

# Pega o CSV automaticamente
csv_file = [f for f in os.listdir(path) if f.endswith(".csv")][0]
csv_file = os.path.join(path, csv_file)

# ----------------------
# 2️⃣ Carrega o dataset
# ----------------------
# Para que o describe() e o modelo funcionem, é crucial tratar '?' como nulo.
df = pd.read_csv(csv_file, na_values='?')
print("\nPrimeiras 10 linhas do dataset:")
print(df.head(10))

print("\nInformações do dataset:")
df.info()

print("\nEstatísticas descritivas:")
print(df.describe())

# ----------------------
# 3️⃣ Tratamento dos dados
# ----------------------
print("\nVerificando valores nulos no dataset:")
print(df.isnull().sum())

# Remove linhas com valores nulos
df = df.dropna()

# Converte o target "Result" para 0/1
df["Result"] = df["Result"].map({"negative": 0, "positive": 1})

# --- AJUSTE PONTUAL E ESSENCIAL ---
# Converte a coluna categórica "Gender" para um formato numérico (0 e 1).
# Sem isso, a análise estatística é falha e o modelo não pode ser treinado.
df["Gender"] = df["Gender"].map({"Female": 0, "Male": 1})

X = df.drop("Result", axis=1)
y = df["Result"]

print(f"\nDataset após remover nulos: {df.shape[0]} linhas, {df.shape[1]} colunas")

# ----------------------
# 4️⃣ Treino da árvore de decisão (30 execuções)
# ----------------------
acuracias = []

for i in range(30):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=i
    )
    modelo = DecisionTreeClassifier(max_depth=5, random_state=i, criterion='entropy')
    modelo.fit(X_train, y_train)
    y_pred = modelo.predict(X_test)
    acuracias.append(accuracy_score(y_test, y_pred))

# Impressão das acurácias
print("\nAcurácias nas 30 execuções:")
for idx, a in enumerate(acuracias):
    print(f"{a:.2f}", end=", " if idx < len(acuracias)-1 else "\n")

media = sum(acuracias) / len(acuracias)
print("\nMédia das acurácias:", f"{media:.3f}")

# ----------------------
# 5️⃣ Treino da árvore final para análise e regras
# ----------------------
modelo_final = DecisionTreeClassifier(max_depth=5, criterion='entropy', random_state=42)
modelo_final.fit(X, y)

# Nomes das colunas em português
caracteristicas_names_pt = [
    "Idade", "Sexo", "Frequência cardíaca", "Pressão sistólica",
    "Pressão diastólica", "Açúcar no sangue", "CK-MB", "Troponina"
]

# Classes do target em português
rotulo_name_pt = ["Risco Baixo", "Risco Alto"]

# ----------------------
#  Regras IF-THEN
# ----------------------
print("\n" + "="*50)
print("REGRAS DA ÁRVORE DE DECISÃO (formato IF-THEN)")
print("="*50)
regras_texto = export_text(modelo_final, feature_names=caracteristicas_names_pt)
print(regras_texto)


# ----------------------
# 7️ Visualização da árvore
# ----------------------
plt.figure(figsize=(20, 12))
plot_tree(
    modelo_final,
    feature_names=caracteristicas_names_pt,
    class_names=rotulo_name_pt,
    filled=True,
    rounded=True,
    fontsize=10
)
plt.show()
