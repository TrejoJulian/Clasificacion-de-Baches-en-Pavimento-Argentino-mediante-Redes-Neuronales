# Detección de Baches en Pavimento mediante Redes Neuronales

Código de los experimentos del trabajo *"Clasificación de Baches en Pavimento Argentino mediante Redes Neuronales: Un Enfoque Iterativo con PotholeNet y YOLOv8"*.

El proyecto compara dos enfoques para detectar baches, entrenados y evaluados sobre un **mismo dataset unificado** con una partición estratificada compartida, de modo que la comparación entre ambos sea directa:

- **PotholeNet** — un clasificador binario fully-connected entrenado desde cero, usado como línea de base.
- **YOLOv8n** — un detector de objetos preentrenado en COCO, ajustado mediante fine-tuning y adaptado a clasificación binaria.

## Contenido del repositorio

| Archivo | Descripción |
|---|---|
| `PotholeNet.ipynb` | Entrenamiento y evaluación del clasificador fully-connected. |
| `Entrenamiento_YOLO.ipynb` | Fine-tuning y evaluación de YOLOv8n como detector y como clasificador binario. |

Ambos notebooks están pensados para ejecutarse en **Google Colab con GPU** (Entorno de ejecución → Cambiar tipo de entorno de ejecución → GPU). Las celdas de entrenamiento usan `device=0`, por lo que requieren una GPU activa.

## Requisitos previos

- Una cuenta de Google (para Colab).
- Una cuenta de Kaggle con un token de API (los datasets se descargan desde Kaggle).

No hace falta instalar nada localmente: cada notebook instala sus dependencias en la primera celda (`ultralytics`, `kaggle`, etc.).

## Configuración de las credenciales de Kaggle

Los notebooks descargan los datasets directamente desde Kaggle, así que necesitás cargar tu token de API como un **secreto de Colab**. Se hace una sola vez por cuenta.

**1. Obtener el token en Kaggle.**
Iniciá sesión en Kaggle, entrá a *Settings* (desde tu foto de perfil) y, en la sección **API**, hacé clic en **Create New API Token**. Se descarga un archivo `kaggle.json` que contiene tu usuario y tu clave de API.

**2. Cargar el token como secreto en Colab.**
Con el notebook abierto en Colab, abrí el panel lateral izquierdo y hacé clic en el ícono de la **llave** (*Secrets*). Luego *Add new secret* y completá:

- **Name:** `KAGGLE_TOKEN`
- **Value:** tu token de API de Kaggle.
- Activá el toggle **Notebook access** para que el notebook pueda leerlo.

**3. Listo.**
La primera celda de cada notebook lee ese secreto automáticamente:

```python
import os
from google.colab import userdata
os.environ['KAGGLE_TOKEN'] = userdata.get('KAGGLE_TOKEN')
!kaggle config set -n token -v $KAGGLE_TOKEN
```

## Cómo ejecutar

En cualquiera de los dos notebooks, ejecutá las celdas en orden, de arriba hacia abajo, **en una sola sesión** (el sistema de archivos de Colab se reinicia al cerrar la sesión). El flujo general es:

1. Instalación de dependencias y credenciales de Kaggle.
2. Descarga y descompresión de los datasets.
3. Armado del dataset unificado y la partición.
4. Entrenamiento.
5. Evaluación e impresión de métricas / gráficos.

## Outputs que genera cada notebook

### `Entrenamiento_YOLO.ipynb`

- `runs/detect/baches_yolov8n/` — carpeta que crea Ultralytics con el resultado del entrenamiento. Incluye los pesos del modelo (`weights/best.pt` y `weights/last.pt`) y los gráficos que YOLO produce automáticamente (curvas de entrenamiento, matriz de confusión, ejemplos de predicción).
- `runs/detect/baches_yolov8n/weights/best.onnx` — el modelo exportado a formato ONNX por la última celda.

### `PotholeNet.ipynb`

Este notebook **no guarda el modelo en disco**, el clasificador se entrena y queda en memoria durante la sesión.

## Notas

- Ambos notebooks fijan semillas (NumPy, PyTorch y la partición) para favorecer la reproducibilidad. Dentro de una misma sesión de Colab, ejecutados en orden, los resultados deberían repetirse; entre máquinas o versiones distintas de las librerías pueden aparecer variaciones menores.
