import kagglehub
import pandas as pd
import os
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
import matplotlib.pyplot as plt
import numpy as np # Importado para lidar com o array de input

# ===================================================================
# 1. SETUP E CARREGAMENTO DOS DADOS
# ===================================================================
print(">>> ETAPA 1: Carregando e preparando os dados...")

# Baixa o dataset do Kaggle
path = kagglehub.dataset_download("fatemehmohammadinia/heart-attack-dataset-tarik-a-rashid")
csv_file = [f for f in os.listdir(path) if f.endswith(".csv")][0]
csv_file = os.path.join(path, csv_file)

# Carrega e trata o dataset
df = pd.read_csv(csv_file, na_values='?').dropna()
df.rename(columns={'class': 'Result'}, inplace=True)
df["Result"] = df["Result"].map({"negative": 0, "positive": 1})
df["Gender"] = df["Gender"].map({"Female": 0, "Male": 1})

# Separa os dados em Features (X) e Target (y)
X = df.drop("Result", axis=1)
y = df["Result"]

print(">>> Dados prontos.")

# ===================================================================
# 2. TREINAMENTO E VALIDAÇÃO DO MODELO
# ===================================================================
print("\n>>> ETAPA 2: Treinando e validando o modelo (isso pode levar um momento)...")

acuracias = []
for i in range(30):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=i
    )
    modelo = DecisionTreeClassifier(max_depth=5, random_state=i, criterion='entropy')
    modelo.fit(X_train, y_train)
    y_pred = modelo.predict(X_test)
    acuracias.append(accuracy_score(y_test, y_pred))

media_acuracia = sum(acuracias) / len(acuracias)
print(f">>> Validação concluída. Acurácia média: {media_acuracia:.2%}")

# ===================================================================
# 3. TREINAMENTO DO MODELO FINAL PARA PREVISÃO
# ===================================================================
print("\n>>> ETAPA 3: Treinando o modelo final com todos os dados...")

# Treina o modelo final com 100% dos dados para ter a melhor performance na previsão.
modelo_final = DecisionTreeClassifier(max_depth=5, criterion='entropy', random_state=42)
modelo_final.fit(X, y)

print(">>> Modelo final pronto para fazer previsões.")

# ===================================================================
# 4. (OPCIONAL) ANÁLISE E VISUALIZAÇÃO DO MODELO
# ===================================================================
# Esta seção pode ser comentada se você quiser ir direto para a previsão.

# --- Define os nomes em português para os relatórios ---
caracteristicas_names_pt = [
    "Idade", "Sexo", "Frequência Cardíaca", "Pressão Sistólica",
    "Pressão Diastólica", "Açúcar no Sangue", "CK-MB", "Troponina"
]
rotulo_name_pt = ["Risco Baixo", "Risco Alto"]

# --- Extrai e exibe as regras IF-THEN ---
print("\n--- Regras da Árvore de Decisão (formato IF-THEN) ---")
regras_texto = export_text(modelo_final, feature_names=caracteristicas_names_pt)
print(regras_texto)

# --- Visualização Gráfica ---
print("\nGerando a visualização gráfica da árvore...")
plt.figure(figsize=(25, 15))
plot_tree(
    modelo_final, feature_names=caracteristicas_names_pt, class_names=rotulo_name_pt,
    filled=True, rounded=True, fontsize=10, precision=2
)
plt.savefig("arvore_decisao.png")
# plt.show() # Comentado para não pausar o script antes da parte interativa

# ===================================================================
# 5. SIMULADOR DE DIAGNÓSTICO INTERATIVO
# ===================================================================
print("\n" + "="*60)
print("     🩺 SIMULADOR DE PREVISÃO DE RISCO DE ATAQUE CARDÍACO 🩺")
print("="*60)
print("Por favor, insira os dados do paciente abaixo.")

# --- Coleta dos Inputs do Usuário ---
try:
    # Coleta cada dado, convertendo para o tipo numérico correto (int ou float)
    idade = int(input("1. Idade do paciente: "))
    sexo = int(input("2. Sexo (0 para Feminino, 1 para Masculino): "))
    freq_cardiaca = int(input("3. Frequência cardíaca (em batimentos por minuto): "))
    pressao_sistolica = int(input("4. Pressão arterial sistólica (ex: 120): "))
    pressao_diastolica = int(input("5. Pressão arterial diastólica (ex: 80): "))
    acucar_sangue = float(input("6. Nível de açúcar no sangue (em mg/dL): "))
    ck_mb = float(input("7. Nível de CK-MB (em ng/mL): "))
    troponina = float(input("8. Nível de Troponina (em ng/mL): "))

    # --- Preparação dos Dados para o Modelo ---
    # O modelo espera receber os dados como um array 2D (uma lista dentro de outra lista)
    dados_paciente = np.array([[
        idade, sexo, freq_cardiaca, pressao_sistolica,
        pressao_diastolica, acucar_sangue, ck_mb, troponina
    ]])

    # --- Previsão e Resultado ---
    previsao = modelo_final.predict(dados_paciente)
    probabilidades = modelo_final.predict_proba(dados_paciente)

    print("\n" + "-"*60)
    print("                       RESULTADO DO DIAGNÓSTICO")
    print("-"*60)

    # Interpreta o resultado da previsão (0 ou 1)
    if previsao[0] == 1:
        print("\n  >> DIAGNÓSTICO: 🔴 RISCO ALTO de ataque cardíaco.")
    else:
        print("\n  >> DIAGNÓSTICO: 🟢 RISCO BAIXO de ataque cardíaco.")

    # Mostra a confiança do modelo na previsão
    confianca = probabilidades[0][previsao[0]] * 100
    print(f"\n  (Confiança do modelo nesta previsão: {confianca:.2f}%)")
    print("\n" + "="*60)


except ValueError:
    print("\nERRO: Você inseriu um valor inválido. Por favor, insira apenas números.")
except Exception as e:
    print(f"\nOcorreu um erro inesperado: {e}")

