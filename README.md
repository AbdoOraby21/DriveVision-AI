# DriveVision AI 🚗

**Semantic Segmentation for Road Scene Understanding**

DriveVision AI is a deep learning project designed to understand road scenes through semantic segmentation. It identifies and classifies pixels in road images into semantic categories, helping distinguish roads, vehicles, pedestrians, buildings, sidewalks, and other scene elements.

The project uses U-Net with a ResNet34 encoder and provides image and video segmentation through a FastAPI backend and a React-based frontend.

## ✨ Features

- Semantic segmentation of road scenes.
- U-Net architecture with a pretrained ResNet34 encoder.
- 31 semantic classes.
- Three model experiments with different training strategies.
- Image segmentation through REST API.
- Video segmentation through REST API.
- Interactive web interface.
- GPU acceleration using CUDA when available.
- Experiment evaluation and visualization tools.

## 🧠 Model Architecture

| Component | Configuration |
|---|---|
| Architecture | U-Net |
| Encoder | ResNet34 |
| Encoder Weights | ImageNet |
| Input Channels | 3 |
| Number of Classes | 31 |
| Input Resolution | 320 × 240 |
| Framework | PyTorch |
| Segmentation Library | Segmentation Models PyTorch |

## 📊 Experiments & Results

Three experiments were conducted to evaluate different training strategies.

| Experiment | Training Strategy | Test Pixel Accuracy | Test mIoU |
|---|---|---:|---:|
| Experiment 01 | Baseline | 88.9206% | 34.7134% |
| Experiment 02 | ImageNet Normalization + Augmentation | 88.6901% | 33.5965% |
| Experiment 03 | Class-Weighted Loss + Normalization + Augmentation | 87.4565% | **37.3366%** |

**Best Test mIoU: Experiment 03 — 37.3366%.**

These results are from the CamVid test split. Further model improvements should be evaluated using the validation split.

## 🖼️ Visual Results

### Experiment Comparison

![Experiment Comparison](outputs/comparison/experiment_comparison.png)

### Test Predictions

![Test Predictions](outputs/visualizations/test_predictions.png)

### Class Legend

![Class Legend](outputs/visualizations/class_legend.png)

## 🛠️ Technologies

### AI & Backend
- Python
- PyTorch
- Torchvision
- Segmentation Models PyTorch
- FastAPI
- OpenCV
- NumPy
- Pillow
- ImageIO FFmpeg

### Frontend
- React
- Vite
- Tailwind CSS
- Axios
- Recharts
- Lucide React

## 📁 Project Structure

```text
DriveVision-AI/
│
├── backend/
│   ├── main.py
│   ├── inference.py
│   ├── model_manager.py
│   └── requirements.txt
│
├── frontend/
│   ├── public/
│   ├── src/
│   ├── package.json
│   └── package-lock.json
│
├── src/
│   ├── model.py
│   ├── dataset.py
│   ├── train.py
│   ├── train_exp03.py
│   ├── evaluate.py
│   └── visualization and analysis scripts
│
├── dataset/
│   └── class_mapping.json
│
├── outputs/
│   ├── comparison/
│   ├── confusion_analysis/
│   ├── exp03/
│   ├── inference/
│   ├── predictions/
│   └── visualizations/
│
├── reports/
│
├── requirements.txt
├── .gitignore
└── README.md
```

## ⚙️ Installation

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/DriveVision-AI.git
cd DriveVision-AI
```

### 2. Create a Python Environment

Python 3.11 is recommended.

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Install PyTorch

Install PyTorch and Torchvision using the official installation selector according to your operating system and CUDA configuration:

https://pytorch.org/get-started/locally/

### 4. Install Python Dependencies

```bash
pip install -r requirements.txt
```

### 5. Prepare the Dataset

The CamVid dataset is not included in this repository.

Obtain the dataset separately and organize it into the directory structure expected by `src/dataset.py`:

```text
CamVid/
├── train/
├── train_labels/
├── val/
├── val_labels/
├── test/
└── test_labels/
```

The project uses `dataset/class_mapping.json` to map RGB mask colors to class IDs.

### 6. Prepare Model Checkpoints

Trained model checkpoints are not included because of their large file sizes.

Place the corresponding checkpoint files inside a `checkpoints/` directory:

```text
checkpoints/
├── best_model.pth
├── exp02_best_model.pth
├── exp03_best_model.pth
├── last_model.pth
├── exp02_last_model.pth
└── exp03_last_model.pth
```

The API loads models lazily when they are requested.

## 🚀 Running the Application

### Backend

Open a terminal:

```powershell
cd backend
python -m uvicorn main:app --reload
```

The backend runs at:

```text
http://127.0.0.1:8000
```

API documentation:

```text
http://127.0.0.1:8000/docs
```

### Frontend

Open another terminal:

```bash
cd frontend
npm install
npm run dev
```

Open the local URL displayed by Vite.

## 🔌 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Backend welcome endpoint |
| GET | `/api/health` | API health check |
| GET | `/api/models` | Available model information |
| POST | `/api/predict` | Image segmentation |
| POST | `/api/predict-video` | Video segmentation |

## 📈 Evaluation & Analysis

The project includes scripts for:

- Model training and evaluation.
- Per-class Intersection over Union (IoU).
- Mean Intersection over Union (mIoU).
- Pixel accuracy.
- Confusion matrix analysis.
- Experiment comparison.
- Prediction visualization.
- Class distribution analysis.

## ⚠️ Important Notes

- The CamVid dataset is not included.
- Model checkpoint files are not included.
- PyTorch installation depends on the available hardware.
- The reported metrics correspond to the test split used in the experiments.
- The frontend requires the backend API to be running.

## 🔮 Future Improvements

- Temporal consistency for video segmentation.
- Improved segmentation of small and rare classes.
- Further model optimization and inference acceleration.
- Additional training experiments.
- Improved video processing stability.

## 👨‍💻 Author

**Abdelrahman Mohamed Oraby (Abdo Oraby)**

AI & Data Science Student

GitHub: https://github.com/AbdoOraby21

---

*DriveVision AI — Understanding Road Scenes Through Deep Learning.*