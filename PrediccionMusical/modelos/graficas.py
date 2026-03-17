import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures

# Cargar dataset
df = pd.read_csv(r"Data\dataset_final_modelo.csv")

X_cols = [
    "STABILITY_INDEX",
    "TENSION_INDEX",
    "INEQUALITY_INDEX",
    "SOCIAL_PARTICIPATION",
    "POLITICAL_CHANGE"
]

targets = [
    "hedonismo_estabilidad",
    "resistencia_tension",
    "serenidad_tradicion",
    "vulnerabilidad_introspeccion"
]

colors = ['red', 'green', 'blue', 'orange', 'purple']

for target in targets:
    y = df[target].values
    plt.figure(figsize=(18, 6))
    plt.title(f"Regresiones simples y polinómicas para {target}", fontsize=16)

    for i, col in enumerate(X_cols):
        X = df[[col]].values
        X_sorted_idx = X[:, 0].argsort()
        X_sorted = X[X_sorted_idx]

        # Regresión lineal
        model_lin = LinearRegression().fit(X, y)
        y_pred_lin = model_lin.predict(X)
        y_pred_lin_sorted = y_pred_lin[X_sorted_idx]

        # Regresión polinómica grado 2
        poly = PolynomialFeatures(degree=2)
        X_poly = poly.fit_transform(X)
        model_poly = LinearRegression().fit(X_poly, y)
        y_pred_poly = model_poly.predict(X_poly)
        y_pred_poly_sorted = y_pred_poly[X_sorted_idx]

        # Graficar scatter y líneas
        plt.scatter(X, y, color='gray', alpha=0.3)  # puntos reales
        plt.plot(X_sorted, y_pred_lin_sorted, color=colors[i], linestyle='-', label=f'Lineal {col}')
        plt.plot(X_sorted, y_pred_poly_sorted, color=colors[i], linestyle='--', label=f'Polinómica G2 {col}')

    plt.xlabel("Valores de X")
    plt.ylabel(target)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.show()