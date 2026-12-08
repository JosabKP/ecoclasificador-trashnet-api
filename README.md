# EcoClasificador TrashNet API

Servicio web REST construido con **FastAPI** y **ONNX Runtime (INT8)** para clasificar fotografías de residuos sólidos domiciliarios en **6 categorías** (`Cartón`, `Vidrio`, `Metal`, `Papel`, `Plástico` y `Otros residuos`), entregando en lenguaje claro el contenedor de reciclaje recomendado y la acción previa sugerida.

Proyecto desarrollado para la **Evaluación Sumativa 4 · Machine Learning (INACAP)** por **Gustavo Olivera, Jorge Navarro y Diego Díaz (Grupo 8)**.

---

## Estructura del repositorio

- `app.py`: API REST con endpoints `GET /`, `GET /health` y `POST /predict`, preprocesamiento idéntico al entrenamiento (`128x128` RGB, `MEDIA = [0.6724, 0.6378, 0.6021]`, `STD = [0.2043, 0.2062, 0.2289]`) y guía de reciclaje.
- `trashnet_cnn_int8.onnx`: Modelo `CNNTrashNet` exportado a ONNX y cuantizado dinámicamente a **INT8** (~4.5 MB).
- `requirements.txt`: Dependencias livianas para producción sin PyTorch ni TensorFlow (apto para el límite de 512 MB de RAM en Render Free).

---

## Cómo usar la API

### 1. Probar desde Swagger UI (`/docs`)
1. Abre `/docs` en el navegador (localmente `http://127.0.0.1:8000/docs` o en Render `<tu-url>.onrender.com/docs`).
2. Despliega **`POST /predict`** → **`Try it out`**.
3. En el campo **`archivo`**, selecciona una imagen (`.jpg`, `.png` o `.webp`) de un envase o residuo.
4. Presiona **`Execute`** para obtener la categoría, el porcentaje de confianza, el nivel de certeza y el contenedor recomendado.

### 2. Verificar disponibilidad (`/health`)
```bash
curl https://<tu-url>.onrender.com/health
```
Respuesta esperada (`HTTP 200`):
```json
{"estado": "ok"}
```

### 3. Consultar `/predict` por línea de comandos
```bash
curl -X POST "https://<tu-url>.onrender.com/predict" \
  -F "archivo=@ejemplo_vidrio.jpg"
```

---

## Ejecución local

```bash
pip install -r requirements.txt
uvicorn app:app --host 0.0.0.0 --port 8000
```

---

## Despliegue en Render (Plan Free)

- **Branch:** `main`
- **Build Command:** `pip install -r requirements.txt`
- **Start Command:** `uvicorn app:app --host 0.0.0.0 --port $PORT`
- **Environment Variable:** `PYTHON_VERSION=3.11.9`

> **Nota sobre uso responsable:** Los datos provienen del dataset público TrashNet sin información personal de terceros. El servicio es una herramienta de apoyo educativo y operativo para puntos limpios.
