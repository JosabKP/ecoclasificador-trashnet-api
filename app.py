"""API REST EcoClasificador TrashNet con FastAPI y ONNX Runtime (INT8)."""

import io
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

MODEL_PATH = Path(__file__).parent / "trashnet_cnn_int8.onnx"

MEDIA = np.array([0.6724, 0.6378, 0.6021], dtype=np.float32).reshape(3, 1, 1)
STD = np.array([0.2043, 0.2062, 0.2289], dtype=np.float32).reshape(3, 1, 1)
IMG_SIZE = (128, 128)

CLASES_EN = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
CLASES_ES = ["Cartón", "Vidrio", "Metal", "Papel", "Plástico", "Otros residuos"]

GUIA_RECICLAJE: dict[str, dict[str, str]] = {
    "Cartón": {
        "contenedor": "Contenedor Azul — Papel y Cartón",
        "accion": "Desarmar y aplastar la caja, retirar cintas adhesivas gruesas y verificar que no tenga restos de comida o grasa.",
    },
    "Vidrio": {
        "contenedor": "Contenedor Verde — Vidrio",
        "accion": "Vaciar líquidos, enjuagar ligeramente y retirar tapas plásticas o metálicas antes de depositar.",
    },
    "Metal": {
        "contenedor": "Contenedor Gris Claro / Amarillo — Latas y Metales",
        "accion": "Enjuagar el envase, escurrir bien y aplastar ligeramente la lata para optimizar el volumen del contenedor.",
    },
    "Papel": {
        "contenedor": "Contenedor Azul — Papel y Cartón",
        "accion": "Depositar limpio y seco, sin espirales metálicos ni plastificados. No incluir servilletas usadas.",
    },
    "Plástico": {
        "contenedor": "Contenedor Amarillo — Envases Plásticos (PET/HDPE)",
        "accion": "Vaciar por completo, enjuagar, comprimir la botella o envase y depositar revisando el sello numérico de reciclaje.",
    },
    "Otros residuos": {
        "contenedor": "Contenedor Negro / Gris Oscuro — Basura No Reciclable",
        "accion": "Residuo mixto, sucio o no valorizable en reciclaje estándar; depositar en basurero general.",
    },
}

app = FastAPI(
    title="EcoClasificador TrashNet API",
    description=(
        "Servicio de clasificación visual de residuos sólidos domiciliarios en 6 categorías "
        "mediante CNN optimizada en ONNX Runtime (INT8) para despliegue liviano en Render."
    ),
    version="1.0.0",
)

_sesion: ort.InferenceSession | None = None


def obtener_sesion() -> ort.InferenceSession:
    """Carga y reutiliza la sesión de ONNX Runtime en CPU."""
    global _sesion
    if _sesion is None:
        if not MODEL_PATH.exists():
            raise RuntimeError(f"No se encontró el modelo ONNX en {MODEL_PATH}")
        opciones = ort.SessionOptions()
        opciones.intra_op_num_threads = 1
        opciones.inter_op_num_threads = 1
        _sesion = ort.InferenceSession(
            str(MODEL_PATH), opciones, providers=["CPUExecutionProvider"]
        )
    return _sesion


def softmax(logits: np.ndarray) -> np.ndarray:
    """Calcula probabilidades normalizadas numéricamente estables."""
    desplazados = logits - np.max(logits)
    exp_vals = np.exp(desplazados)
    return exp_vals / np.sum(exp_vals)


def preprocesar_imagen(datos: bytes) -> np.ndarray:
    """Aplica exactamente el mismo preprocesamiento que el entrenamiento (128x128 RGB NCHW)."""
    try:
        with Image.open(io.BytesIO(datos)) as img:
            img_rgb = img.convert("RGB").resize(IMG_SIZE, Image.BILINEAR)
            arr = np.asarray(img_rgb, dtype=np.float32) / 255.0
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(
            status_code=400,
            detail="El archivo enviado no corresponde a una imagen válida (JPG, PNG o WEBP).",
        ) from exc

    tensor = (arr.transpose(2, 0, 1) - MEDIA) / STD
    return tensor[None, ...].astype(np.float32)


def clasificar_certeza(prob: float) -> str:
    """Genera un indicador legible para usuarios no técnicos en punto limpio."""
    if prob >= 0.75:
        return "Alta (>= 75%)"
    if prob >= 0.50:
        return "Media (50% - 75%) — considerar verificación visual"
    return "Baja (< 50%) — se recomienda verificación visual humana"


@app.on_event("startup")
def precargar_modelo() -> None:
    """Precarga la sesión ONNX al iniciar Uvicorn si el archivo está presente."""
    if MODEL_PATH.exists():
        obtener_sesion()


@app.get("/")
def inicio() -> dict[str, str]:
    """Información general del servicio y rutas disponibles."""
    return {
        "servicio": "EcoClasificador TrashNet API",
        "version": "v1.0",
        "salud": "/health",
        "prediccion": "/predict",
        "documentacion": "/docs",
    }


@app.get("/health")
def health() -> dict[str, str]:
    """Endpoint de monitoreo de disponibilidad para Render."""
    return {"estado": "ok"}


@app.post("/predict")
async def predict(archivo: UploadFile = File(...)) -> dict[str, Any]:
    """Clasifica una fotografía de residuo y entrega recomendación de reciclaje."""
    datos = await archivo.read()
    if not datos:
        raise HTTPException(status_code=400, detail="El archivo recibido está vacío.")

    x = preprocesar_imagen(datos)
    sesion = obtener_sesion()
    nombre_entrada = sesion.get_inputs()[0].name
    logits = sesion.run(None, {nombre_entrada: x})[0][0]
    probs = softmax(logits)

    idx = int(np.argmax(probs))
    clase_es = CLASES_ES[idx]
    prob_max = float(probs[idx])
    guia = GUIA_RECICLAJE[clase_es]

    return {
        "clase": clase_es,
        "clase_ingles": CLASES_EN[idx],
        "probabilidad": round(prob_max, 4),
        "confianza_porcentaje": f"{prob_max * 100:.1f}%",
        "nivel_certeza": clasificar_certeza(prob_max),
        "contenedor_recomendado": guia["contenedor"],
        "accion_recomendada": guia["accion"],
        "probabilidades_por_clase": {
            nombre: round(float(p), 4) for nombre, p in zip(CLASES_ES, probs)
        },
    }
