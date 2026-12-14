# AgroVision Altiplano

**Sistema inteligente y explicable de diagnóstico fitopatológico para hojas de papa (*Solanum tuberosum*) con despliegue offline en CPU.**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white)
![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-INT8%20Quantized-005CED)
![XAI](https://img.shields.io/badge/Explainable%20AI-Grad--CAM%20%26%20Attention-1B4332)

---

## Resumen del Proyecto

**AgroVision Altiplano** es una solución end-to-end de visión por computadora diseñada para apoyar el diagnóstico temprano de enfermedades foliares en cultivos de papa del Altiplano peruano (Puno), funcionando **100 % offline en CPU**.

El proyecto abarca el ciclo completo de Machine Learning:
- **Curación y partición estratificada** de **3 076 fotografías reales de campo** (`Project-AgML/potato_leaf_disease_classification`) en **7 clases fitopatológicas**: *Bacteria*, *Fungi*, *Healthy*, *Nematode*, *Pest*, *Phytopthora (Tizón Tardío / Rancha)* y *Virus*.
- **Comparativa experimental** entre una arquitectura convolucional (**ResNet-50**) y un **Vision Transformer (`ViT-B/16`)**.
- **Explicabilidad visual (XAI)** mediante **Grad-CAM** (CNN) y **Mapas de Auto-Atención `[CLS] → 14×14`** (ViT) para validar qué zonas de la hoja sustentan cada predicción.
- **Optimización para producción** con exportación a **ONNX** y **cuantización dinámica INT8** (reducción de peso **3.86×**, de 327.6 MB a 84.8 MB, manteniendo >90.9 % de precisión y **80.2 ms** de latencia en CPU).
- **Aplicación de escritorio en Python (`Tkinter` + `ONNX Runtime`)** con carga de fotografías, superposición interactiva del mapa de atención, distribución de probabilidades, recomendaciones agronómicas contextualizadas y exportación de reportes visuales en PNG.

---

## Resultados Principales (Conjunto de Prueba Independiente, n = 462)

| Modelo / Formato | Parámetros / Tamaño | Accuracy Test | Macro-F1 Test | ROC-AUC Macro | Latencia CPU |
|---|---:|---:|---:|---:|---:|
| **ResNet-50 (CNN · PyTorch FP32)** | 23.52 M | 89.83 % | 89.46 % | 0.9871 | 54.6 ms |
| **ViT-B/16 (Transformer · PyTorch FP32)** | 85.80 M | **91.13 %** | **91.04 %** | **0.9926** | 130.0 ms |
| **ViT-B/16 (ONNX INT8 · Producción)** | **84.81 MB (3.86×)** | **90.91 %** | **90.70 %** | — | **80.2 ms** |

### F1-Score por Clase (`ViT-B/16`)
| Bacteria | Fungi | Healthy | Nematode | Pest | Phytopthora (Rancha) | Virus |
|---:|---:|---:|---:|---:|---:|---:|
| **98.22 %** | 87.00 % | 88.89 % | **90.00 %** | 88.77 % | **91.43 %** | **92.99 %** |

---

## Resultados Visuales y Explicabilidad (XAI)

### Comparativa de Métricas y Matrices de Confusión
![Comparativa de Métricas](docs/figuras/fig05_comparativa_metricas.png)
![Matrices de Confusión](docs/figuras/fig04_matrices_confusion.png)

### Explicabilidad Visual (Grad-CAM vs. Mapas de Atención ViT-B/16)
![Explicabilidad Grad-CAM y ViT](docs/figuras/fig06_explicabilidad_gradcam_vit.png)

### Aplicación de Escritorio y Reporte Agronómico Exportable
![Aplicación de Escritorio](docs/figuras/fig08_app_escritorio_demo.png)
![Reporte de Diagnóstico](docs/figuras/fig09_reporte_diagnostico_demo.png)

---

## Estructura del Repositorio

```text
AgroVision-Altiplano/
├── app/
│   ├── app_agrovision.py                          # Código fuente de la aplicación de escritorio (Tkinter + ONNX Runtime)
│   ├── requirements.txt                           # Dependencias mínimas de inferencia en CPU
│   └── muestras_prueba/                           # 14 fotografías reales de prueba (2 por cada una de las 7 clases)
├── notebooks/
│   └── AgroVision_Altiplano_ViT_CNN_GradCAM.ipynb # Pipeline completo: EDA, entrenamiento, evaluación, XAI y exportación ONNX INT8
├── models/
│   ├── comparativa_modelos.csv                    # Tabla comparativa de métricas y latencias
│   └── model_metadata.json                        # Metadatos del modelo y base de conocimiento agronómico
├── dataset/
│   ├── README_dataset.md                          # Ficha técnica y distribución de clases del dataset
│   └── metadata.csv                               # Índice completo con etiquetas y particiones (train/val/test)
├── docs/
│   └── figuras/                                   # Gráficos de EDA, curvas de entrenamiento, XAI y capturas de la aplicación
└── README.md
```

> **Nota sobre pesos del modelo y dataset crudo:** Los checkpoints PyTorch (`.pt`), el modelo cuantizado (`agrovision_vit_int8.onnx`, 84.8 MB) y las 3 076 imágenes crudas no se versionan directamente en Git por buenas prácticas de tamaño. Puedes reproducir el entrenamiento y la exportación ONNX INT8 ejecutando el cuaderno [`notebooks/AgroVision_Altiplano_ViT_CNN_GradCAM.ipynb`](notebooks/AgroVision_Altiplano_ViT_CNN_GradCAM.ipynb).

---

## Cómo Ejecutar la Aplicación Localmente

1. **Clonar el repositorio e instalar dependencias:**
   ```bash
   git clone https://github.com/Cjs-black/AgroVision-Altiplano.git
   cd AgroVision-Altiplano
   pip install -r app/requirements.txt
   ```
2. **Generar o colocar el modelo ONNX INT8** (`agrovision_vit_int8.onnx`) dentro de la carpeta `models/` (junto a `model_metadata.json`).
3. **Ejecutar la aplicación de escritorio:**
   ```bash
   python app/app_agrovision.py
   ```
4. Selecciona cualquiera de las 14 hojas incluidas en `app/muestras_prueba/` o carga una fotografía propia, ajusta la opacidad del mapa de atención y exporta el diagnóstico en PNG.

---

## Stack Tecnológico

- **Deep Learning:** PyTorch, `torchvision`, `timm` (`ResNet-50`, `ViT-B/16`)
- **Explicabilidad (XAI):** Grad-CAM, Attention Rollout / Self-Attention Maps (`[CLS]` token)
- **Optimización e Inferencia:** ONNX, ONNX Runtime (Cuantización Dinámica INT8 en CPU)
- **Aplicación de Escritorio:** Python, Tkinter, Pillow, NumPy
- **Análisis y Visualización:** Pandas, Scikit-learn, Matplotlib, Seaborn

---

## Autor

**Carlos Javier Rosales Arocutipa**  
Ingeniería de Sistemas — Universidad Nacional del Altiplano (UNA-Puno)
