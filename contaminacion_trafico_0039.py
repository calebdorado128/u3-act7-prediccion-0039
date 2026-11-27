# =====================================================
# PROBLEMA 15: Predicción de CONTAMINACIÓN (PM2.5) a partir de TRÁFICO VEHICULAR
# Aprendizaje Supervisado - Regresión Lineal
# HECHO POR CALEB DORADO NC = 0039
# =====================================================

# 1️⃣ IMPORTAR LIBRERÍAS
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# 2️⃣ CREAR LOS DATOS (simulamos 20 mediciones)
# Tráfico vehicular en vehículos por hora (entre 200 y 2000)
np.random.seed(42)  # Para que los resultados sean siempre iguales
trafico = np.random.uniform(200, 2000, 20)

# Niveles de contaminación generados con una fórmula + ruido realista
# Fórmula base: PM2.5 ≈ 15 + 0.04*(trafico - 200)
contaminacion = 15 + 0.04 * (trafico - 200) + np.random.normal(0, 5, 20)

# Crear tabla (DataFrame)
datos = pd.DataFrame({
    'Trafico_vehicular': trafico,
    'Contaminacion_PM25': contaminacion
})

print("📊 Primeros 5 datos:")
print(datos.head())

# 3️⃣ SEPARAR EN "ENTRENAMIENTO" Y "PRUEBA"
# X = entrada (tráfico vehicular), y = salida (nivel de contaminación)
X = datos[['Trafico_vehicular']]   # debe ser matriz (con doble corchete)
y = datos['Contaminacion_PM25']    # vector

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
# test_size=0.2 → 80% para entrenar, 20% para probar

# 4️⃣ ENTRENAR EL MODELO
modelo = LinearRegression()
modelo.fit(X_train, y_train)   # ¡Aquí el modelo "aprende"!

# 5️⃣ HACER PREDICCIONES
predicciones = modelo.predict(X_test)

# 6️⃣ EVALUAR EL MODELO
mse = mean_squared_error(y_test, predicciones)
r2 = r2_score(y_test, predicciones)

print(f"\n🎯 Error cuadrático medio (MSE): {mse:.2f}")
print(f"📈 R² (qué tan bien ajusta, 1 es perfecto): {r2:.3f}")
print(f"📐 Fórmula aprendida: PM2.5 = {modelo.intercept_:.2f} + {modelo.coef_[0]:.2f} * Trafico")

# 7️⃣ PREDECIR UN CASO NUEVO
nuevo_trafico = pd.DataFrame({'Trafico_vehicular': [1200]})  # flujo de 1200 vehículos/hora
contaminacion_predicha = modelo.predict(nuevo_trafico)
print(f"\n🚗 Para un tráfico de 1200 vehículos/h, la contaminación predicha es: {contaminacion_predicha[0]:.2f} µg/m³")

# 8️⃣ VISUALIZAR RESULTADOS
plt.figure(figsize=(10, 6))
sns.set_theme(style="whitegrid")

# Puntos de entrenamiento (azul) y prueba (rojo)
sns.scatterplot(x=X_train['Trafico_vehicular'], y=y_train,
                color='blue', s=80, label='Entrenamiento')
sns.scatterplot(x=X_test['Trafico_vehicular'], y=y_test,
                color='red', s=80, label='Prueba', marker='X')

# Línea de regresión
x_linea = pd.DataFrame({'Trafico_vehicular': np.linspace(200, 2000, 100)})
y_linea = modelo.predict(x_linea)
plt.plot(x_linea, y_linea, color='green', linewidth=2, label='Línea del modelo')

# Punto de la predicción nueva
plt.scatter(1200, contaminacion_predicha, color='orange',
            s=150, marker='*', zorder=5, label='Nueva predicción')

plt.title(' Predicción de Contaminación (PM2.5) a partir de Tráfico Vehicular 0039', fontsize=14, fontweight='bold')
plt.xlabel('Tráfico vehicular (vehículos/h)')
plt.ylabel('Nivel de contaminación PM2.5 (µg/m³)')
plt.legend()
plt.tight_layout()
plt.show()

print("Hecho por Caleb Dorado NC = 0039")