import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_squared_error, r2_score

# Cargar dataset
df = pd.read_csv(r"Data\dataset_final_modelo.csv")

X_cols = [
    "STABILITY_INDEX",
    "TENSION_INDEX",
    "INEQUALITY_INDEX",
    "SOCIAL_PARTICIPATION",
    "POLITICAL_CHANGE"
]

y = df["hedonismo_estabilidad"].values

# Abrir archivo para guardar resultados
with open("resultados_hedonismo.txt", "w") as f:

    f.write("===== HEDONISMO_ESTABILIDAD =====\n\n")
    print("===== HEDONISMO_ESTABILIDAD =====\n")

# -------- REGRESIONES SIMPLES --------
for col in X_cols:
    X = df[[col]].values
    
    # Lineal
    model = LinearRegression().fit(X, y)
    y_pred = model.predict(X)
    
    r2 = r2_score(y, y_pred)
    mse = mean_squared_error(y, y_pred)
    rmse = np.sqrt(mse)
    
    print(f"[LINEAL SIMPLE] X={col}")
    print(f"R2: {r2:.4f} | MSE: {mse:.4f} | RMSE: {rmse:.4f}")
    
    # Polinómica grado 2
    poly = PolynomialFeatures(degree=2)
    X_poly = poly.fit_transform(X)
    
    model_p = LinearRegression().fit(X_poly, y)
    y_pred_p = model_p.predict(X_poly)
    
    r2_p = r2_score(y, y_pred_p)
    mse_p = mean_squared_error(y, y_pred_p)
    rmse_p = np.sqrt(mse_p)
    
    print(f"[POLINOMICA G2] X={col}")
    print(f"R2: {r2_p:.4f} | MSE: {mse_p:.4f} | RMSE: {rmse_p:.4f}\n")

# -------- REGRESION MULTIPLE --------
X = df[X_cols].values

model = LinearRegression().fit(X, y)
y_pred = model.predict(X)

r2 = r2_score(y, y_pred)
mse = mean_squared_error(y, y_pred)
rmse = np.sqrt(mse)

print("[LINEAL MULTIPLE]")
print(f"R2: {r2:.4f} | MSE: {mse:.4f} | RMSE: {rmse:.4f}\n")

# -------- POLINOMICA MULTIPLE --------
poly = PolynomialFeatures(degree=2)
X_poly = poly.fit_transform(X)

model_p = LinearRegression().fit(X_poly, y)
y_pred_p = model_p.predict(X_poly)

r2_p = r2_score(y, y_pred_p)
mse_p = mean_squared_error(y, y_pred_p)
rmse_p = np.sqrt(mse_p)

print("[POLINOMICA MULTIPLE G2]")
print(f"R2: {r2_p:.4f} | MSE: {mse_p:.4f} | RMSE: {rmse_p:.4f}")