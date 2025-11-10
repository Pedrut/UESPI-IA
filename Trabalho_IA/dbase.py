import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def treinar_modelo():

    # 1. Carregamento do Dataset
    url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
    columns = ['Pregnancies','Glucose','BloodPressure','SkinThickness','Insulin','BMI','DiabetesPedigreeFunction','Age','Outcome']

    df = pd.read_csv(url, names=columns)
    print("\n Dataset carregado com sucesso!")
    print(df.head())

    # 2. Análise de correlação
    plt.figure(figsize=(8,6))
    sns.heatmap(df.corr(), annot=True, cmap='coolwarm')
    plt.title("Mapa de Correlação entre Atributos")
    plt.tight_layout()
    plt.savefig("heatmap_correlacao.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("Heatmap de correlação salvo como 'heatmap_correlacao.png'")


    # 3. Preparação dos Dados
    X = df.drop('Outcome', axis=1)
    y = df['Outcome']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # 4. Treinamento do Modelo de IA
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_model.fit(X_train, y_train)

    # 5. Avaliação do Modelo
    y_pred = rf_model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\n Acurácia do modelo Random Forest: {acc*100:.2f}%\n")

    print("Relatório de Classificação:\n", classification_report(y_test, y_pred))

    # 6. Matriz de Confusão
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6,4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title("Matriz de Confusão - Random Forest")
    plt.xlabel("Previsto")
    plt.ylabel("Real")
    plt.tight_layout()
    plt.savefig("matriz_confusao.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("Matriz de confusão salva como 'matriz_confusao.png'")


    # 7. Salvamento do Modelo e Scaler
    joblib.dump(rf_model, "modelo_ia.joblib")
    joblib.dump(scaler, "scaler.joblib")
    print("Modelo e scaler salvos com sucesso!")

    return scaler, rf_model


if __name__ == "__main__":
    treinar_modelo()
