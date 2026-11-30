# 🛣️ RoadVision AI

### Smarter Roads. Safer Tomorrow.

**AI-Powered Road Damage Detection & Infrastructure Intelligence Platform**

RoadVision AI is a computer vision research project designed to detect, analyze and visualize road surface damage using a custom-trained YOLO object detection model. The platform combines deep learning, interactive visual analytics and an accessible web interface to demonstrate how artificial intelligence can support infrastructure inspection and maintenance.

**Developed by:** Abhishek Kumar  
**Institution:** Southern Alberta Institute of Technology (SAIT)  
**Specialization:** Integrated Artificial Intelligence  
**Year:** 2026

---

## 🌐 Live Application

**Launch RoadVision AI:**  
https://roadvision-ai-2026.streamlit.app

---

## 📌 Project Overview

Traditional road inspections often require manual observation, significant time and human resources. RoadVision AI explores an automated approach to identifying visible road surface defects through computer vision.

The application allows users to upload road photographs, perform object detection, visualize identified damage and export detection results.

## 🎯 Project Objectives

- Detect visible road surface damage using deep learning.
- Identify and classify different types of road defects.
- Visualize detected damage through bounding boxes.
- Provide adjustable detection confidence thresholds.
- Explore AI-assisted infrastructure inspection.
- Deploy a trained computer vision model through an interactive web application.

---

## 🔍 Supported Damage Categories

| Category | Description |
|---|---|
| Longitudinal Crack | Cracks running parallel to the road direction. |
| Transverse Crack | Cracks running across the road surface. |
| Alligator Crack | Interconnected cracks resembling alligator skin. |
| Pothole | Localized cavities or depressions in the road surface. |

Class labels are obtained directly from the trained model checkpoint.

---

## 🚀 Key Features

- Custom-trained YOLO object detection model.
- Interactive road image inspection workspace.
- Original and annotated image visualization.
- Adjustable confidence and IoU thresholds.
- Configurable inference resolution.
- Detection confidence scores.
- Interactive detection analytics.
- Downloadable annotated images and results.
- Research and evaluation workspace.
- Responsive charcoal and amber interface.
- CPU-based inference without paid external APIs.

---

## 🧠 Technology Stack

| Technology | Application |
|---|---|
| Python | Core application development |
| YOLO / Ultralytics | Object detection |
| PyTorch | Deep learning framework |
| OpenCV | Image processing |
| Pillow | Image handling |
| NumPy | Numerical operations |
| Pandas | Detection data analysis |
| Plotly | Interactive visualizations |
| Streamlit | Web application interface |
| Google Colab | Model development and training |
| GitHub | Version control |
| Streamlit Community Cloud | Application deployment |

---

## 📊 Dataset

The project uses the **Road Damage Dataset 2022 (RDD2022)**, a publicly available dataset developed for road damage detection research.

The dataset contains road surface images collected across multiple countries and includes annotated road damage categories.

Dataset reference:

https://github.com/sekilab/RoadDamageDetector

The complete training dataset is not included in this repository to reduce repository size.

---

## ⚙️ System Architecture

```text
Road Image Upload
        |
        v
Image Processing
        |
        v
Custom YOLO Model
        |
        v
Object Detection
        |
        v
Bounding Boxes & Confidence Scores
        |
        v
Interactive Analytics
        |
        v
Visualization & Export
```

## 🔬 Model Development

The model development workflow includes:

1. Dataset collection and preparation.
2. Image and annotation validation.
3. Training dataset configuration.
4. YOLO model training using Google Colab.
5. Model validation and evaluation.
6. Exporting trained model weights.
7. Integration with Streamlit.
8. Cloud deployment and inference testing.

The deployed application uses the trained `best.pt` checkpoint rather than retraining the model during inference.

---

## 📈 Model Evaluation

The research evaluation process considers the following object detection metrics:

| Metric | Purpose |
|---|---|
| Precision | Measures the reliability of positive detections. |
| Recall | Measures the proportion of actual damage instances detected. |
| mAP@50 | Evaluates detection performance at an IoU threshold of 0.50. |
| mAP@50–95 | Evaluates performance across multiple IoU thresholds. |
| Confusion Matrix | Examines classification performance and errors. |
| Precision-Recall Curve | Visualizes the relationship between precision and recall. |

Quantitative performance results should be obtained from the original training and validation outputs. No unverified accuracy scores are claimed.

---

## 📁 Repository Structure

```text
RoadVision-AI/
│
├── app.py
├── best.pt
├── requirements.txt
├── packages.txt
├── README.md
└── .gitignore
```

| File | Purpose |
|---|---|
| app.py | Main Streamlit application |
| best.pt | Custom-trained YOLO model weights |
| requirements.txt | Python dependencies |
| packages.txt | System-level dependencies |
| README.md | Project documentation |
| .gitignore | Version control exclusions |

---

## 💻 Local Installation

### 1. Clone the repository

```bash
git clone https://github.com/abhi-on-git00/-RoadVision-AI.git
```

### 2. Navigate to the project directory

```bash
cd -- -RoadVision-AI
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Verify model weights

Ensure the trusted `best.pt` checkpoint is available in the project directory.

### 5. Launch the application

```bash
streamlit run app.py
```

---

## ☁️ Cloud Deployment

RoadVision AI is deployed using Streamlit Community Cloud.

Deployment configuration:

- Branch: `main`
- Entry point: `app.py`
- Model checkpoint: `best.pt`
- Inference environment: CPU

Model compatibility, available memory and dependency versions may affect cloud inference performance.

---

## 🌍 Potential Applications

- Municipal infrastructure monitoring.
- Road maintenance planning.
- Transportation research.
- Smart city initiatives.
- Preliminary road damage screening.
- Computer vision education and research.

These represent potential applications rather than validated commercial deployments.

---

## ⚠️ Limitations

- Detection performance depends on training data quality.
- Poor lighting, shadows and image blur may reduce detection reliability.
- Small or partially visible defects may be missed.
- False-positive and false-negative detections are possible.
- CPU inference may be slower than GPU inference.
- The application does not determine structural road safety.
- The system requires further validation before real-world operational use.

RoadVision AI is an academic research prototype and is not a certified infrastructure inspection system.

---

## 🔮 Future Improvements

- Real-time video-based damage detection.
- GPS-enabled damage mapping.
- Road damage severity estimation.
- Automated infrastructure inspection reports.
- Mobile application integration.
- Geographic information system integration.
- Expanded training datasets.
- Improved model optimization and edge deployment.

---

## 🔐 Responsible AI & Security

RoadVision AI emphasizes transparent and responsible use of artificial intelligence.

Users should:

- Upload only authorized road photographs.
- Avoid uploading images containing unnecessary personal information.
- Use trusted model checkpoints.
- Independently verify important detection results.
- Avoid relying exclusively on automated predictions for safety-critical decisions.

---

## 👨‍💻 About the Developer

**Abhishek Kumar**

Applied AI and Data Science student at the Southern Alberta Institute of Technology, with interests in machine learning, computer vision, natural language processing and practical AI application development.

### Other AI Projects

- **MacroLens AI:** Financial intelligence and predictive analytics.
- **LegalMind AI:** NLP-powered legal contract intelligence.
- **RoadVision AI:** Computer vision and infrastructure intelligence.

**GitHub:** https://github.com/abhi-on-git00

---

## 🙏 Acknowledgements

- Southern Alberta Institute of Technology (SAIT)
- RDD2022 research contributors
- Ultralytics
- PyTorch
- Streamlit
- The open-source AI and computer vision community

---

*RoadVision AI — Exploring the future of intelligent infrastructure through computer vision.*

**Developed for academic research and educational purposes | 2026**
