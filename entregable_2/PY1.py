import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.preprocessing import MinMaxScaler, LabelEncoder, OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn import metrics
from sklearn.impute import SimpleImputer



datos = pd.read_csv('cars_precio.csv')

datos = datos.rename(columns={
    'name':'Nombre','description':'Descripcion','make':'Marca','model':'Modelo',
    'year':'Año','price':'Precio','engine':'Motor','cylinders':'Cilindros',
    'fuel':'Combustible','mileage':'Kilometraje','transmission':'Transmision',
    'trim':'Version','body':'Carroceria','doors':'Puertas',
    'exterior_color':'Color_Exterior','interior_color':'Color_Interior',
    'drivetrain':'Traccion'
})



imputer = SimpleImputer(strategy='median')
datos[['Precio','Cilindros','Kilometraje']] = imputer.fit_transform(
    datos[['Precio','Cilindros','Kilometraje']]
)

datos = datos.query('Precio > 0 and Cilindros > 0')

# HISTOGRAMAS
fig, axes = plt.subplots(2, 2)

axes[0, 0].hist(datos['Precio'], bins=30, edgecolor='black', color='steelblue')
axes[0, 0].set_title('Price Distribution')
axes[0, 0].set_xlabel('Precio ($)')
axes[0, 0].set_ylabel('Frequency')
axes[0, 0].grid(axis='y', alpha=0.3)

axes[0, 1].hist(datos['Año'], bins=15, edgecolor='black', color='royalblue')
axes[0, 1].set_title('Distribución del Año')
axes[0, 1].set_xlabel('Año')
axes[0, 1].set_ylabel('Frecuencia')
axes[0, 1].grid(axis='y', alpha=0.3)

axes[1, 0].hist(datos['Kilometraje'], bins=30, edgecolor='black', color='seagreen')
axes[1, 0].set_title('Distribución del Kilometraje')
axes[1, 0].set_xlabel('Kilometraje')
axes[1, 0].set_ylabel('Frecuencia')
axes[1, 0].grid(axis='y', alpha=0.3)

axes[1, 1].hist(datos['Cilindros'], bins=10, edgecolor='black', color='mediumorchid')
axes[1, 1].set_title('Distribución de Cilindros')
axes[1, 1].set_xlabel('Número de Cilindros')
axes[1, 1].set_ylabel('Frecuencia')
axes[1, 1].grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.show()


# PREPROCESAMIENTO

datos = datos.drop(['Nombre', 'Descripcion'], axis=1)

num_cols = datos.select_dtypes(include=['int64', 'float64']).columns
cat_cols = datos.select_dtypes(include=['object']).columns

imputer_num = SimpleImputer(strategy='median')
datos[num_cols] = imputer_num.fit_transform(datos[num_cols])

imputer_cat = SimpleImputer(strategy='most_frequent')
datos[cat_cols] = imputer_cat.fit_transform(datos[cat_cols])

encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
encoded = encoder.fit_transform(datos[cat_cols])
encoded_df = pd.DataFrame(encoded, columns=encoder.get_feature_names_out(cat_cols))

datos = datos.drop(cat_cols, axis=1)
datos = pd.concat([datos.reset_index(drop=True), encoded_df.reset_index(drop=True)], axis=1)

print(datos.head())


# MODELO
X = datos.drop('Precio', axis=1)
y = datos['Precio']


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


scaler = MinMaxScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

print("normalizado")
print(X_train[:5])

X_train = pd.DataFrame(X_train, columns=X.columns)
X_test = pd.DataFrame(X_test, columns=X.columns)

print(X_train.head())


modelo = LinearRegression()
modelo.fit(X_train, y_train)


predicciones = modelo.predict(X_test)

y_pred = predicciones

print("Valores ")
print(y_test.head())

print("Predicciones ")
print(y_pred[:5])

print(y_test)     
print(y_pred)     
print(metrics.mean_absolute_error(y_test, y_pred))
print(metrics.r2_score(y_test, y_pred))



vector1 = np.array([1, 2, 3])
vector2 = np.array([4, 5, 6])

print("Producto punto:", np.dot(vector1, vector2))
print("Norma:", np.linalg.norm(vector1))

A = np.array([[2, 1], [1, 3]])
B = np.array([8, 13])

print("Solución sistema:", np.linalg.solve(A, B))

print("Media:", np.mean(datos['Precio']))
print("Mediana:", np.median(datos['Precio']))

print("Varianza:", np.var(vector1))
print("Desviación:", np.std(vector1))


fig, axes = plt.subplots(2, 2)

axes[0, 0].scatter(y_test, predicciones)
axes[0, 0].set_title('Real vs Predicción')
axes[0, 0].set_xlabel('Valores Reales')
axes[0, 0].set_ylabel('Predicciones')
axes[0, 0].grid(alpha=0.3)

errores = y_test - predicciones

axes[0, 1].hist(errores, bins=30, edgecolor='black')
axes[0, 1].set_title('Distribución de Errores')
axes[0, 1].grid(axis='y', alpha=0.3)

axes[1, 0].plot(np.arange(len(y_test)), y_test.values, label='Real')
axes[1, 0].plot(np.arange(len(predicciones)), predicciones, label='Predicción')
axes[1, 0].set_title('Comparación')
axes[1, 0].legend()
axes[1, 0].grid(alpha=0.3)

axes[1, 1].hist(np.abs(errores), bins=30, edgecolor='black')
axes[1, 1].set_title('Error Absoluto')
axes[1, 1].grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.show()