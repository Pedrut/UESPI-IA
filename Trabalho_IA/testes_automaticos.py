import pandas as pd
import joblib
import random
import matplotlib.pyplot as plt
import seaborn as sns

# Carrega o modelo e o scaler salvos
rf_model = joblib.load("modelo_ia.joblib")
scaler = joblib.load("scaler.joblib")

print("\n=== Testes Automáticos do Sistema de Diagnóstico de Diabetes ===\n")

# Função para gerar um paciente aleatório
def gerar_paciente():
    return {
        'Pregnancies': random.randint(0, 10),
        'Glucose': random.randint(70, 200),
        'BloodPressure': random.randint(60, 100),
        'SkinThickness': random.randint(10, 40),
        'Insulin': random.randint(30, 200),
        'BMI': round(random.uniform(18.0, 40.0), 1),
        'DiabetesPedigreeFunction': round(random.uniform(0.1, 2.0), 2),
        'Age': random.randint(18, 70)
    }

# Listas para armazenar os resultados
resultados = []

# Gera e testa 5 pacientes
for i in range(1, 6):
    paciente = pd.DataFrame([gerar_paciente()])
    paciente_scaled = scaler.transform(paciente)
    predicao = rf_model.predict(paciente_scaled)
    prob = rf_model.predict_proba(paciente_scaled)[0][1]

    resultado = "Possível diabetes" if predicao[0] == 1 else "Sem indícios de diabetes"

    # Guarda tudo numa lista para gerar gráficos depois
    resultados.append({
        'Paciente': f'Paciente {i}',
        'Glucose': paciente['Glucose'][0],
        'Probabilidade': prob,
        'Diagnóstico': resultado
    })

    print(f"Paciente {i}:")
    print(paciente.to_string(index=False))
    print(f"→ Diagnóstico: {resultado} ({prob*100:.2f}% de chance de diabetes)\n")
    print("-" * 60)


# Converte resultados em DataFrame
df_resultados = pd.DataFrame(resultados)
print("\nResumo dos Testes:\n", df_resultados)

# Gráfico de Barras - Probabilidade por Paciente
plt.figure(figsize=(8,5))
sns.barplot(data=df_resultados, x='Paciente', y='Probabilidade', hue='Diagnóstico', palette='coolwarm')
plt.title('Probabilidade de Diabetes por Paciente (IA Random Forest)')
plt.ylabel('Probabilidade de Diabetes')
plt.ylim(0, 1)
plt.legend(title='Diagnóstico')
plt.tight_layout()
plt.savefig('resultados_barras.png', dpi=300, bbox_inches='tight')
plt.close()
print(" Gráfico de barras salvo como 'resultados_barras.png'")


# Gráfico de Dispersão - Glucose x Probabilidade
plt.figure(figsize=(7,5))
sns.scatterplot(data=df_resultados, x='Glucose', y='Probabilidade', hue='Diagnóstico', s=120, style='Diagnóstico', palette='coolwarm')
plt.title('Relação entre Glicose e Probabilidade de Diabetes')
plt.xlabel('Nível de Glicose')
plt.ylabel('Probabilidade de Diabetes')
plt.tight_layout()
plt.savefig('dispersao_glucose_prob.png', dpi=300, bbox_inches='tight')
plt.close()
print(" Gráfico de dispersão salvo como 'dispersao_glucose_prob.png'")

print("\n Testes automáticos e geração de imagens concluídos com sucesso!")
