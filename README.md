# Plant Disease Detection using ResNet50 (TFLite Optimized)

This repository contains a **Deep Learning-based Plant Disease Classification System** that uses a **fine-tuned ResNet50 model** trained on the **PlantVillage dataset**.  
The trained model is optimized and exported to **TensorFlow Lite (FP16)** format for efficient real-time prediction — ideal for mobile and embedded systems.

---

## Overview

**Goal:**  
Detect plant leaf diseases from images using a pre-trained ResNet50 model through **Transfer Learning**.  
This system can identify multiple plant diseases accurately and can be integrated into mobile apps or IoT-based agricultural devices.

---

## Model Details

| Feature | Description |
|----------|--------------|
| **Base Model** | ResNet50 (Pre-trained on ImageNet) |
| **Framework** | TensorFlow / Keras |
| **Dataset** | PlantVillage (Color Images) |
| **Input Shape** | 224 × 224 × 3 |
| **Optimization** | TFLite FP16 Quantization |
| **Output** | Disease class (Softmax probabilities) |

---

## Project Structure

```

plant-disease-resnet50/
│
├── 📁 notebooks/
│   └── datase_with_streamlit.ipynb        # Training notebook (Colab)
│
├── 📁 model/
│   ├── plant_disease_resnet50_full_fp16.tflite  # Optimized TFLite model
│   └── label_map.txt                       # Disease label names
│
├── 📁 app/
│   ├── app.py                              # Streamlit web app
│   └── requirements.txt                    # Dependencies
│
├── 📁 dataset/
│   └── sample_leaf_images/                 # Example input images
│
├── README.md                               # Project documentation
└── LICENSE                                 # Open source license

````

---

## How to Run (Streamlit App)

1. **Clone the repository:**
   ```bash
   git clone https://github.com/<your-username>/plant-disease-resnet50.git
   cd plant-disease-resnet50/app
   ```

2. **Install dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

3. **Run the Streamlit app:**

   ```bash
   streamlit run app.py
   ```

4. **Upload a leaf image** and get disease prediction instantly 🌿

---

## Model Conversion to TFLite

```python
# Example conversion code
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite_model = converter.convert()

with open("plant_disease_resnet50_full_fp16.tflite", "wb") as f:
    f.write(tflite_model)
```

This optimized model can be deployed on mobile (Android / iOS) or IoT platforms like **Raspberry Pi**.

---

Here’s your updated **Team Members & Contributions** table based on your details:

---

## Team Members & Contributions

| Name                  | Role                        | Contribution                                                                                             |
| --------------------- | --------------------------- | -------------------------------------------------------------------------------------------------------- |
| **Mahfuz Hasan Reza** | Team Lead & ESP32 Developer | Developed code for ESP32 and ESP32-CAM, managed overall project workflow, and documented implementation. |
| **Provat Kundu**      | ML Model Developer          | Trained the ResNet50 model on the PlantVillage dataset and optimized it for TFLite FP16.                 |
| **Sumaiya Supti**     | Researcher & Pi Developer   | Conducted research and developed code for Raspberry Pi integration.                                      |
| **Fahmida**           | Hardware Specialist         | Set up hardware components and ensured correct interfacing with ESP32 and Pi systems.                    |
| **Zareen**            | Researcher & Pi Developer   | Assisted in research and coding for Raspberry Pi integration and system testing.                         |

---

If you want, I can also **write a polished “README Team Contribution” section** ready to paste directly into your repo README.md with proper formatting and acknowledgment to your faculty member Tasmi. Do you want me to do that?
                                            |

---

## Results

| Metric                  | Value                   |
| ----------------------- | ----------------------- |
| **Training Accuracy**   | ~97%                    |
| **Validation Accuracy** | ~95%                    |
| **Model Size (TFLite)** | ~40 MB (FP16 optimized) |

---

## Future Scope

* Mobile App Integration (Android/iOS)
* Cloud API for large-scale farm monitoring
* IoT edge deployment for real-time leaf analysis

---

## License

This project is licensed under the **MIT License** – you are free to use, modify, and distribute with attribution.

---

## ❤️ Acknowledgment

Special thanks to **PlantVillage Dataset contributors** and the **TensorFlow/Keras community** for enabling this work.

Heartfelt thanks to **Sidratul Tanzila Tasmi** Ma’am for her continuous guidance, encouragement, and valuable feedback throughout the project.