# ===================================================================
# app.py - Simulador de Risco de Ataque Cardíaco com Streamlit
# ===================================================================

# 1. IMPORTAÇÃO DAS BIBLIOTECAS
import streamlit as st
import pandas as pd
import kagglehub
import os
from sklearn.tree import DecisionTreeClassifier
import numpy as np

# ===================================================================
# 2. CONFIGURAÇÃO DA PÁGINA E CACHE DO MODELO
# ===================================================================

# Configura o título e o ícone que aparecem na aba do navegador
st.set_page_config(page_title="Diagnóstico Cardíaco", page_icon="❤️", layout="centered")

# --- Cache do Modelo ---
# @st.cache_data é um "truque" do Streamlit para não ter que treinar o modelo toda vez
# que o usuário mexe em algo na página. Ele treina uma vez e guarda o modelo na memória.
@st.cache_data
def treinar_modelo():
    print("Iniciando carga de dados e treinamento do modelo...")
    # Baixa o dataset (isso também fica em cache)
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

    # Treina o modelo final com 100% dos dados
    modelo_final = DecisionTreeClassifier(max_depth=5, criterion='entropy', random_state=42)
    modelo_final.fit(X, y)
    
    print("Modelo treinado com sucesso!")
    return modelo_final

# Carrega o modelo treinado (só executa na primeira vez)
modelo = treinar_modelo()

# ===================================================================
# 3. CONSTRUÇÃO DA INTERFACE DO SITE
# ===================================================================

# --- Título e Descrição ---
st.title("🩺 Simulador de Risco de Ataque Cardíaco")
st.write("""
Esta ferramenta utiliza um modelo de Machine Learning (Árvore de Decisão) para prever o risco de um evento cardíaco com base em 8 indicadores clínicos. 
**Preencha os dados do paciente abaixo para receber o diagnóstico.**
""")
st.markdown("---")

# --- Formulário de Inputs ---
st.header("Informações do Paciente")

# Cria duas colunas para organizar os inputs
col1, col2 = st.columns(2)

with col1:
    idade = st.number_input("1. Idade", min_value=1, max_value=120, value=55, step=1)
    sexo = st.selectbox("2. Sexo", options=[0, 1], format_func=lambda x: "Feminino" if x == 0 else "Masculino")
    freq_cardiaca = st.number_input("3. Frequência Cardíaca (bpm)", min_value=20, max_value=220, value=70)
    pressao_sistolica = st.number_input("4. Pressão Sistólica (mmHg)", min_value=40, max_value=250, value=120)

with col2:
    pressao_diastolica = st.number_input("5. Pressão Diastólica (mmHg)", min_value=30, max_value=160, value=80)
    acucar_sangue = st.number_input("6. Açúcar no Sangue (mg/dL)", min_value=30, max_value=600, value=100)
    ck_mb = st.number_input("7. Nível de CK-MB (ng/mL)", min_value=0.0, max_value=100.0, value=2.0, step=0.1, format="%.2f")
    troponina = st.number_input("8. Nível de Troponina (ng/mL)", min_value=0.0, max_value=11.0, value=0.01, step=0.01, format="%.3f")
# --- Botão de Previsão e Exibição do Resultado ---
st.markdown("---")
if st.button("Analisar e Prever Diagnóstico", type="primary"):
    # Prepara os dados para o modelo
    dados_paciente = np.array([[
        idade, sexo, freq_cardiaca, pressao_sistolica,
        pressao_diastolica, acucar_sangue, ck_mb, troponina
    ]])

    # Faz a previsão e obtém as probabilidades
    previsao = modelo.predict(dados_paciente)
    probabilidades = modelo.predict_proba(dados_paciente)
    
    # Pega a probabilidade específica da classe "Risco Alto" (que é a classe 1)
    prob_risco_alto = probabilidades[0][1]

    # Exibe o resultado com base em limiares de probabilidade
    st.header("Resultado do Diagnóstico")

    if prob_risco_alto > 0.70: # Limiar para Risco Alto (70%)
        confianca = prob_risco_alto * 100
        st.error(f"🔴 RISCO ALTO de ataque cardíaco (Confiança: {confianca:.2f}%)")
        st.warning("Este resultado indica uma alta probabilidade de evento cardíaco. Recomenda-se atenção médica imediata.")
    
    elif prob_risco_alto < 0.30: # Limiar para Risco Baixo (30%)
        confianca = (1 - prob_risco_alto) * 100 # Confiança no Risco Baixo
        st.success(f"🟢 RISCO BAIXO de ataque cardíaco (Confiança: {confianca:.2f}%)")
        st.info("A probabilidade de um evento cardíaco é baixa. Continue monitorando a saúde e seguindo as orientações médicas.")
        
    else: # Faixa intermediária para Risco Médio
        confianca = prob_risco_alto * 100
        st.warning(f"🟡 RISCO MÉDIO/INDETERMINADO (Probabilidade de Risco Alto: {confianca:.2f}%)")
        st.info("O modelo indica uma situação de incerteza, não sendo possível classificar claramente como alto ou baixo risco. Recomenda-se monitoramento e, se possível, exames adicionais para um diagnóstico conclusivo.")

    # --- Rodapé de Aviso ---
    st.markdown("VALEUU")


