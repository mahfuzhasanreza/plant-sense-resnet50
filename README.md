<div align="center">

# PlantSense — ResNet50 Disease Classifier

**Transfer-learning model that classifies 38 plant leaf conditions from the PlantVillage dataset, exported to TensorFlow Lite for edge inference**

[![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org)
[![TFLite](https://img.shields.io/badge/TensorFlow_Lite-FP16-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/lite)
[![Colab](https://img.shields.io/badge/Trained_on-Google_Colab-F9AB00?logo=googlecolab&logoColor=white)](https://colab.research.google.com)
[![Dataset](https://img.shields.io/badge/Dataset-PlantVillage-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset)

[Demo video](https://youtu.be/vgtTrY1KByk) · [Live site](https://yourplantsense.vercel.app) · [Project page](https://www.mahfuzhasanreza.dev/projects/plantsense)

</div>

---

## Table of contents

- [Overview](#overview)
- [Where this fits](#where-this-fits)
- [Results](#results)
- [Dataset](#dataset)
- [Model architecture](#model-architecture)
- [Training pipeline](#training-pipeline)
- [Using the TFLite model](#using-the-tflite-model)
- [Reproducing the training](#reproducing-the-training)
- [Streamlit demo](#streamlit-demo)
- [Repository structure](#repository-structure)
- [Classes](#classes)
- [Related repositories](#related-repositories)
- [Team](#team)
- [Acknowledgements](#acknowledgements)

## Overview

PlantSense is a low-cost IoT system that photographs a plant leaf, classifies its disease with a ResNet50 model, shows the result on the device, and records every scan in the cloud.

This repository holds the **machine-learning part**: the Colab notebook that trains the classifier and the exported TensorFlow Lite model. A ResNet50 backbone pre-trained on ImageNet extracts features, and a small dense head learns the 38 PlantVillage classes. The result runs on a Raspberry Pi 5 inside the PlantSense device.

## Where this fits

```mermaid
flowchart LR
    subgraph Train["Training (this repo)"]
        DS[("PlantVillage<br/>54,305 images")] --> NB["Colab notebook<br/>ResNet50 + dense head"]
        NB --> TFL["TFLite model"]
    end
    TFL -.->|deployed to| PI
    CAM["ESP32-CAM"] -- "JPEG" --> HUB["ESP32 hub"]
    HUB -- "HTTP upload" --> PI["Raspberry Pi 5<br/>FastAPI + TFLite"]
    PI -- "result" --> API["Cloud API"] --> WEB["Web dashboard"]

    style NB fill:#16a34a,color:#fff,stroke:#15803d
    style TFL fill:#16a34a,color:#fff,stroke:#15803d
```

## Results

Measured in the training notebook on the PlantVillage colour images:

| Split | Accuracy |
| --- | --- |
| Training (final epoch) | 99.1% |
| Validation (best epoch) | 98.7% |
| **Test (held out)** | **98.4%** |

| Property | Value |
| --- | --- |
| Classes | 38 |
| Input | 224 × 224 × 3 |
| TFLite model | `plant_disease_resnet50_full_fp16.tflite`, ~49 MB (FP16) |

> The test set comes from the same PlantVillage distribution (lab photos on a plain background). Expect lower accuracy on field photos taken with the ESP32-CAM.

## Dataset

| Property | Value |
| --- | --- |
| Source | [PlantVillage (Kaggle: abdallahalidev/plantvillage-dataset)](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset), `color` subset |
| Images | 54,305 |
| Classes | 38 (14 crops, healthy + diseased) |
| Split | 80% train · 10% validation · 10% test (seed 1337) |

## Model architecture

```mermaid
flowchart LR
    IN["Input<br/>224×224×3"] --> PRE["resnet50.preprocess_input<br/>(RGB→BGR, ImageNet mean)"]
    PRE --> RN["ResNet50 backbone<br/>ImageNet weights · frozen"]
    RN --> GAP["Global average pool<br/>2048-d"]
    GAP --> D1["Dense 1024 · ReLU<br/>L2 1e-4"]
    D1 --> BN["BatchNorm"]
    BN --> DO["Dropout 0.5"]
    DO --> OUT["Dense 38 · Softmax"]

    style RN fill:#64748b,color:#fff
```

| Layer | Output | Trainable |
| --- | --- | --- |
| ResNet50 (`include_top=False`, `pooling="avg"`) | 2048 | No |
| Dense, ReLU, L2 (1e-4) | 1024 | Yes |
| BatchNormalization | 1024 | Yes |
| Dropout (0.5) | 1024 | — |
| Dense, Softmax | 38 | Yes |

## Training pipeline

```mermaid
flowchart TD
    A["Download PlantVillage via Kaggle API"] --> B["Locate 'color' folder"]
    B --> C["image_dataset_from_directory<br/>224×224 · 80/20 split · seed 1337"]
    C --> D["Split held-out 20% into validation and test"]
    D --> E["resnet50.preprocess_input"]
    E --> F["Extract 2048-d features once<br/>with frozen ResNet50"]
    F --> G["Train dense head on features<br/>Adam 1e-3 · batch 256 · label smoothing 0.05"]
    G --> H["Callbacks: ModelCheckpoint,<br/>EarlyStopping (patience 6),<br/>ReduceLROnPlateau"]
    H --> I["Evaluate on test features"]
    I --> J["Attach head to ResNet50 → full Keras model"]
    J --> K["Convert to TFLite (FP16)"]
```

Pre-computing features means the expensive backbone runs once per image, so the head trains in seconds per epoch even on a CPU. Training stopped early after 9 epochs, restoring the best weights from epoch 3.

## Using the TFLite model

Preprocess exactly as in training: resize to 224×224, keep pixel values in 0–255, then apply `resnet50.preprocess_input`.

```python
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow.keras.applications.resnet50 import preprocess_input

interpreter = tf.lite.Interpreter(model_path="model/plant_disease_resnet50_full_fp16.tflite")
interpreter.allocate_tensors()
inp = interpreter.get_input_details()[0]
out = interpreter.get_output_details()[0]

img = Image.open("leaf.jpg").convert("RGB").resize((224, 224))
x = preprocess_input(np.asarray(img, dtype=np.float32)[None, ...])

interpreter.set_tensor(inp["index"], x)
interpreter.invoke()
probs = interpreter.get_tensor(out["index"])[0]

idx = int(np.argmax(probs))
print(CLASS_NAMES[idx], f"{probs[idx]:.2%}")   # CLASS_NAMES: see "Classes" below
```

On a Raspberry Pi, `tflite-runtime` can replace full TensorFlow (`from tflite_runtime.interpreter import Interpreter`); implement `preprocess_input` with NumPy (flip RGB→BGR, subtract `[103.939, 116.779, 123.68]`).

## Reproducing the training

1. Open `notebooks/datase with stramlet.ipynb` in Google Colab (a GPU runtime is recommended).
2. Upload your own `kaggle.json` API token when prompted (Kaggle → Settings → *Create New Token*).
3. Run the cells in order. They download the dataset, extract features, train the head, evaluate it, and build the full model.
4. Convert the full model to TFLite with FP16 weights:

```python
converter = tf.lite.TFLiteConverter.from_keras_model(full_model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.target_spec.supported_types = [tf.float16]
with open("plant_disease_resnet50_full_fp16.tflite", "wb") as f:
    f.write(converter.convert())
```

## Streamlit demo

The notebook also writes a small Streamlit app (`app.py`) that loads `plant_disease_resnet50_full.keras` and `class_names.json`, accepts a leaf image, and shows the predicted class with a disease description and treatment. In Colab it is exposed through an ngrok tunnel:

```bash
pip install streamlit pyngrok
ngrok authtoken <YOUR_NGROK_TOKEN>
streamlit run app.py
```

## Repository structure

```
plant-sense-resnet50/
├── model/
│   └── plant_disease_resnet50_full_fp16.tflite   # Exported model (FP16)
└── notebooks/
    ├── datase with stramlet.ipynb                 # Training + evaluation + Streamlit app
    └── datase with stramlet (1).ipynb             # Earlier revision of the same notebook
```

## Classes

The model outputs probabilities in this order (alphabetical PlantVillage folder names):

<details>
<summary><b>Show all 38 classes</b></summary>

| # | Label | # | Label |
| --- | --- | --- | --- |
| 0 | Apple___Apple_scab | 19 | Pepper,_bell___healthy |
| 1 | Apple___Black_rot | 20 | Potato___Early_blight |
| 2 | Apple___Cedar_apple_rust | 21 | Potato___Late_blight |
| 3 | Apple___healthy | 22 | Potato___healthy |
| 4 | Blueberry___healthy | 23 | Raspberry___healthy |
| 5 | Cherry_(including_sour)___Powdery_mildew | 24 | Soybean___healthy |
| 6 | Cherry_(including_sour)___healthy | 25 | Squash___Powdery_mildew |
| 7 | Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot | 26 | Strawberry___Leaf_scorch |
| 8 | Corn_(maize)___Common_rust_ | 27 | Strawberry___healthy |
| 9 | Corn_(maize)___Northern_Leaf_Blight | 28 | Tomato___Bacterial_spot |
| 10 | Corn_(maize)___healthy | 29 | Tomato___Early_blight |
| 11 | Grape___Black_rot | 30 | Tomato___Late_blight |
| 12 | Grape___Esca_(Black_Measles) | 31 | Tomato___Leaf_Mold |
| 13 | Grape___Leaf_blight_(Isariopsis_Leaf_Spot) | 32 | Tomato___Septoria_leaf_spot |
| 14 | Grape___healthy | 33 | Tomato___Spider_mites Two-spotted_spider_mite |
| 15 | Orange___Haunglongbing_(Citrus_greening) | 34 | Tomato___Target_Spot |
| 16 | Peach___Bacterial_spot | 35 | Tomato___Tomato_Yellow_Leaf_Curl_Virus |
| 17 | Peach___healthy | 36 | Tomato___Tomato_mosaic_virus |
| 18 | Pepper,_bell___Bacterial_spot | 37 | Tomato___healthy |

</details>

## Related repositories

| Repository | Description |
| --- | --- |
| [plant-sense-client](https://github.com/mahfuzhasanreza/plant-sense-client) | React web dashboard |
| [plant-sense-server](https://github.com/mahfuzhasanreza/plant-sense-server) | Express + MongoDB REST API |
| [plant-sense-esp32-modules](https://github.com/mahfuzhasanreza/plant-sense-esp32-modules) | ESP32 firmware and Raspberry Pi 5 edge server |
| [plant-sense-resnet50](https://github.com/mahfuzhasanreza/plant-sense-resnet50) | ResNet50 training notebook and TFLite model (this repo) |

## Team

| Name | Role |
| --- | --- |
| **Mahfuz Hasan Reza** | ESP32 and web developer: ESP32-CAM and hub firmware, React dashboard, Express API, project workflow, documentation |
| **Provat Kundu** | ML model developer: trained ResNet50 on PlantVillage and exported it to TFLite |
| **Sumaiya Supti** | Researcher and Raspberry Pi developer |
| **Fahmida** | Hardware specialist: component setup and interfacing |
| **Zareen** | Researcher and Raspberry Pi developer, system testing |

Supervised by **Sidratul Tanzila Tasmi**.

## Acknowledgements

- PlantVillage dataset contributors
- TensorFlow / Keras and the ResNet50 ImageNet weights

## License

MIT
