import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA


# cargamos el dataset 
print("Cargando dataset...")

df = pd.read_csv(r'Data\tsort_final_imputado.csv')

print("Filas:", len(df))


# seleccionamos solo las columans que usaremos
features = [
    "valence",
    "energy",
    "tempo",
    "danceability",
    "mode",
    "acousticness",
    "loudness"
]

X = df[features]


# Escalamos las variables para hacerlas compatibles 
print("Escalando variables...")

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


# validamos el numero de cluster 
print("Calculando Elbow Method...")

inertia = []
silhouette_scores = []

K_range = range(2, 10)

for k in K_range:

    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=20
    )

    labels = kmeans.fit_predict(X_scaled)

    inertia.append(kmeans.inertia_)
    silhouette_scores.append(silhouette_score(X_scaled, labels))


# ==========================================
# 5. GRAFICAR ELBOW METHOD
# ==========================================

plt.figure()

plt.plot(K_range, inertia, marker='o')

plt.xlabel("Numero de clusters")
plt.ylabel("Inercia")
plt.title("Elbow Method")

plt.savefig("elbow_method.png")

plt.show()

# graficamos "SILHOUETTE SCORE"
plt.figure()

plt.plot(K_range, silhouette_scores, marker='o')

plt.xlabel("Numero de clusters")
plt.ylabel("Silhouette Score")
plt.title("Silhouette Score por numero de clusters")

plt.savefig("silhouette_scores.png")

plt.show()

# entrenamos "KMEANS" con los 4 clusters

print("Entrenando K-Means con 4 clusters...")

kmeans = KMeans(
    n_clusters=4,
    random_state=42,
    n_init=20
)

clusters = kmeans.fit_predict(X_scaled)

df["cluster"] = clusters

# analizamos la representacion de cada cluster

print("\nResumen de clusters:\n")

cluster_summary = df.groupby("cluster")[features].mean()

print(cluster_summary)

cluster_summary.to_csv("cluster_summary.csv")


# mapeamos clusters a estilos

cluster_labels = {

    0: "hedonismo_estabilidad",
    1: "resistencia_tension",
    2: "vulnerabilidad_introspeccion",
    3: "serenidad_tradicion"

}

df["estilo"] = df["cluster"].map(cluster_labels)


# visualizamos el PCA

print("Generando visualizacion PCA...")

pca = PCA(n_components=2)

X_pca = pca.fit_transform(X_scaled)

plt.figure()

scatter = plt.scatter(
    X_pca[:,0],
    X_pca[:,1],
    c=clusters
)

plt.xlabel("PCA 1")
plt.ylabel("PCA 2")
plt.title("Visualizacion de clusters musicales")

plt.savefig("clusters_pca.png")

plt.show()

# guardamos dataset 
df.to_csv("dataset_con_clusters.csv", index=False)

print("\nDataset final guardado:")
print("dataset_con_clusters.csv")

print("\nProceso completado.")