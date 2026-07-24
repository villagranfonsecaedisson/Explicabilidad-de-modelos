# Explicabilidad de modelos de IA para la gestión del riesgo crediticio

Proyecto final de Aprendizaje Profundo, Maestría en Inteligencia Artificial, Universidad San Francisco de Quito.

Autor: Edisson Villagrán Fonseca.

## Objetivo

Evaluar, comparar e implementar métodos de inteligencia artificial explicable aplicados a modelos predictivos de riesgo crediticio, y determinar su idoneidad técnica, regulatoria y operativa en el contexto del sistema financiero ecuatoriano.

Se comparan seis modelos sobre una muestra estratificada de créditos resueltos de Lending Club: regresión logística (baseline), XGBoost, LightGBM, una red neuronal densa en PyTorch, el modelo fundacional TabPFN y un FT-Transformer entrenado desde cero. A todos se les aplican SHAP, LIME, efectos acumulados locales (ALE) y contraejemplos (DICE).

La red densa y el transformer se implementan de forma nativa en PyTorch. XGBoost, LightGBM y TabPFN usan sus librerías estándar, decisión justificada en el informe.

## Resultados principales

Ningún enfoque de aprendizaje profundo ni TabPFN supera al baseline lineal de forma estadísticamente distinguible: los seis modelos quedan en un rango de AUC de 0.7007 a 0.7118, menor que el error estándar del conjunto de prueba (0.0090). Un bootstrap emparejado confirma que ninguno supera a la regresión logística con significancia.

En ese empate predictivo, la explicabilidad es el criterio que decide. El costo de generar una explicación por instancia varía en varios órdenes de magnitud, desde microsegundos con TreeSHAP hasta 27.1 segundos en TabPFN. La estabilidad de las explicaciones desciende de 0.9964 en los modelos de árboles a 0.9838 en el transformer. El acuerdo entre modelos sobre los factores más importantes es de 0.824 de correlación de rangos.

La recomendación para un caso de uso real en Ecuador es la regresión logística con explicador lineal, complementada con contraejemplos accionables, porque iguala el desempeño de los modelos complejos sin heredar su opacidad ni su costo de explicación.

| Modelo | AUC | KS | F1 |
|---|---|---|---|
| TabPFN | 0.7118 | 0.3128 | 0.4194 |
| Regresión logística | 0.7086 | 0.3060 | 0.4252 |
| FT-Transformer | 0.7061 | 0.3037 | 0.4231 |
| Red densa | 0.7053 | 0.3081 | 0.4247 |
| XGBoost | 0.7048 | 0.3091 | 0.4203 |
| LightGBM | 0.7007 | 0.2942 | 0.4167 |

## Estructura

```
notebooks/explicabilidad_riesgo_crediticio.ipynb   Notebook principal, siete fases
informe/informe.pdf                                Informe en formato de artículo científico
requirements.txt                                   Dependencias con versiones fijadas
data/                                              Ubicación del dataset (no versionado)
```

## Datos

Se usa `accepted_2007_to_2018Q4.csv` del conjunto Lending Club Loan Data, disponible en Kaggle: https://www.kaggle.com/datasets/wordsforthewise/lending-club

El archivo pesa cerca de 1.6 GB y no se versiona. Colóquelo en `data/`. El notebook también lo busca en `/content/` y en Google Drive para funcionar en Colab sin cambios. Solo carga las columnas necesarias y los créditos ya resueltos, leyendo por bloques para acotar el uso de memoria.

## Cómo ejecutar

En Google Colab: abrir el notebook, activar GPU en Entorno de ejecución y ejecutar todas las celdas. La primera celda instala solo los paquetes ausentes.

En un servidor con GPU:

```bash
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace \
    notebooks/explicabilidad_riesgo_crediticio.ipynb
```

La detección de dispositivo es automática (`torch.cuda.is_available()`). TabPFN es lento sin GPU.

## TabPFN: licencia y token

TabPFN descarga sus pesos la primera vez y requiere aceptar la licencia en https://ux.priorlabs.ai y una clave de API. Antes de la celda de TabPFN:

```python
import os
os.environ["TABPFN_TOKEN"] = "su_token"
```

No suba el token al repositorio. Expórtelo en el entorno o manténgalo fuera del notebook versionado.

## Decisiones metodológicas

Se excluyen las variables con fuga de información (las que solo se conocen tras el desembolso). El desbalance se trata con ponderación en la pérdida, sin remuestreo, para no alterar la calibración de las probabilidades. El umbral se elige en validación maximizando F1. Todos los parámetros de preprocesamiento se estiman solo sobre entrenamiento. Una ablación elimina `grade`, `sub_grade` e `int_rate` para separar el aporte del solicitante del de la calificación previa de Lending Club.

## Limitaciones

Partición aleatoria y no temporal (estimaciones optimistas), tamaño de muestra acotado por cómputo, umbral optimizado por F1 y no por costos del negocio, y estabilidad medida remuestreando instancias sin cuantificar la debida al reentrenamiento. Los datos son de Estados Unidos, con sesgo de selección por población rechazada y sin equivalente local del puntaje FICO.

## Relación con el proyecto de titulación

Este trabajo es un avance del proyecto de titulación del autor, que aborda la misma tensión entre desempeño y explicabilidad en riesgo crediticio y la extenderá a datos del sistema financiero ecuatoriano.
