import pandas as pd
import joblib  # para carregar o modelo e o scaler

# Carrega modelo e scaler já treinados
rf_model = joblib.load("modelo_ia.joblib")
scaler = joblib.load("scaler.joblib")

print("\n=== Sistema de Diagnóstico Inteligente de Diabetes ===")

print("\nDigite os dados do paciente conforme solicitado:\n")

Pregnancies = float(input("Número de gestações: "))
Glucose = float(input("Nível de glicose: "))
BloodPressure = float(input("Pressão sanguínea (mm Hg): "))
SkinThickness = float(input("Espessura da pele (mm): "))
Insulin = float(input("Nível de insulina: "))
BMI = float(input("Índice de massa corporal (BMI): "))
DiabetesPedigreeFunction = float(input("Histórico familiar (0–2): "))
Age = float(input("Idade: "))

novo_paciente = pd.DataFrame([{
    'Pregnancies': Pregnancies,
    'Glucose': Glucose,
    'BloodPressure': BloodPressure,
    'SkinThickness': SkinThickness,
    'Insulin': Insulin,
    'BMI': BMI,
    'DiabetesPedigreeFunction': DiabetesPedigreeFunction,
    'Age': Age
}])

novo_paciente_scaled = scaler.transform(novo_paciente)
predicao = rf_model.predict(novo_paciente_scaled)
probabilidade = rf_model.predict_proba(novo_paciente_scaled)[0][1]

print("\n=== Resultado do Diagnóstico ===")
if predicao[0] == 1:
    print(f" Diagnóstico: Possível diabetes ({probabilidade*100:.2f}% de chance)")
else:
    print(f" Diagnóstico: Sem indícios de diabetes ({(1-probabilidade)*100:.2f}% de chance)")

print("\nAnálise concluída — modelo carregado com sucesso!\n")
