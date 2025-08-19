# Projeto: Árvore de Decisão - Ataque Cardíaco

Este projeto utiliza **Python**, **Pandas**, **Scikit-Learn** e **Matplotlib** para treinar e visualizar uma **Árvore de Decisão** com dados de ataques cardíacos. O dataset é baixado automaticamente do Kaggle usando a biblioteca `kagglehub`.

---

## 🚀 Funcionalidades

1. Baixar o dataset do Kaggle automaticamente.
2. Carregar e explorar os dados.
3. Preparar os dados para o modelo (conversão do target para 0/1).
4. Treinar uma Árvore de Decisão em 30 execuções diferentes para avaliar a acurácia.
5. Calcular e exibir as acurácias e a média.
6. Visualizar a árvore de decisão com nomes das colunas e classes em português.

---

## 📦 Bibliotecas utilizadas

- `kagglehub` – baixar datasets do Kaggle.
- `pandas` – manipulação de tabelas (DataFrames).
- `os` – manipulação de arquivos e diretórios.
- `scikit-learn` – criar e treinar modelos de Machine Learning.
  - `DecisionTreeClassifier` – árvore de decisão.
  - `train_test_split` – separar dados em treino e teste.
  - `accuracy_score` – calcular a acurácia.
  - `plot_tree` – visualizar a árvore.
- `matplotlib.pyplot` – plotar gráficos.

---

## 📄 Estrutura do Código

1. **Download do dataset**
```python
path = kagglehub.dataset_download("fatemehmohammadinia/heart-attack-dataset-tarik-a-rashid")
csv_file = [f for f in os.listdir(path) if f.endswith(".csv")][0]
csv_file = os.path.join(path, csv_file)
