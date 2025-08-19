import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import kagglehub
import os

# Baixa dataset
path = kagglehub.dataset_download("fatemehmohammadinia/heart-attack-dataset-tarik-a-rashid")
csv_file = [f for f in os.listdir(path) if f.endswith(".csv")][0]
csv_file = os.path.join(path, csv_file)

# Carrega dataset
df = pd.read_csv(csv_file)

# Converte Result para português
df['Result'] = df['Result'].map({'negative': 'Negativo', 'positive': 'Positivo'})

# Cria o gráfico de dispersão
sns.scatterplot(data=df, x='Blood sugar', y='Age', hue='Result', style='Result', s=100)

# Adiciona título e rótulos
plt.title('Dispersão de Açúcar no Sangue vs Idade por Resultado')
plt.xlabel('Açúcar no sangue (mg/dL)')
plt.ylabel('Idade (anos)')

# Exibe o gráfico
plt.show()
