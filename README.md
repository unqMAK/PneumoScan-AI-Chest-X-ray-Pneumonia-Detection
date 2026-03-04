# PneumoScan AI — Chest X-ray Pneumonia Detection

A deep learning-powered clinical decision support system for automated pneumonia detection from chest X-ray radiographs.

## Models

| Model | Task | Accuracy | Weights |
|-------|------|----------|---------|
| **DenseNet-121** | Pneumonia Classification | 92.5% (P: 90%, R: 99%) | `densenet121_v3.pth` (27 MB) |
| **MobileNetV2** | Image Guardrail (Lung validation) | 100% | `guardrail_mobilenet.pth` (9 MB) |

## Quick Start

### Prerequisites

- **Python 3.8+** (required)
- **pip** (Python package manager)
- **Git** (to clone this repository)
- No GPU required — runs on CPU

### 1. Clone the Repository

```bash
git clone https://github.com/<your-username>/PneumoScan-AI.git
cd PneumoScan-AI
```

### 2. Set Up Virtual Environment

#### Ubuntu / Linux / macOS

```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install fastapi uvicorn python-multipart pillow numpy
```

#### Windows (PowerShell)

```powershell
# Create virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1

# Install dependencies
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install fastapi uvicorn python-multipart pillow numpy
```

#### Windows (Command Prompt)

```cmd
python -m venv venv
venv\Scripts\activate.bat

pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install fastapi uvicorn python-multipart pillow numpy
```

### 3. Run the Application

```bash
python main.py
```

The server will start at **http://localhost:8000**. Open this URL in your browser.

### 4. Using the Application

1. Open **http://localhost:8000** in your browser
2. Upload a chest X-ray image (PA or AP view, grayscale)
3. Click **"Run Analysis"**
4. View the diagnosis (NORMAL / PNEUMONIA) with confidence scores

## If You Don't Have Python Installed

### Ubuntu / Debian

```bash
sudo apt update
sudo apt install python3 python3-pip python3-venv -y
```

### Windows

1. Download Python from [python.org/downloads](https://www.python.org/downloads/)
2. During installation, check **"Add Python to PATH"**
3. Open PowerShell and verify: `python --version`

### macOS

```bash
brew install python3
# or download from python.org/downloads
```

## Project Structure

```
PneumoScan-AI/
├── main.py                         # FastAPI server
├── model.py                        # Model inference (DenseNet-121 + MobileNetV2)
├── densenet121_v3.pth              # Pneumonia classifier weights (27 MB)
├── guardrail_mobilenet.pth         # Guardrail model weights (9 MB)
├── run_server.sh                   # Linux/macOS launch script
├── PneumoScan_AI_Research_Documentation.pdf  # Research documentation
├── public/
│   ├── index.html                  # Frontend (single file)
│   └── img/
│       ├── hero-xray.jpg           # Hero background image
│       └── lung-scan.jpg           # Drop zone background
└── README.md
```

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | Serve the web interface |
| `GET` | `/health` | Health check (model status) |
| `POST` | `/predict` | Guardrail validation + pneumonia classification |
| `POST` | `/validate` | Guardrail-only validation |

## Technical Details

- **Backend**: FastAPI with Uvicorn (Python)
- **ML Framework**: PyTorch (CPU inference only)
- **Frontend**: Vanilla HTML/CSS/JavaScript (no frameworks)
- **UI Design**: Medical-grade SaaS aesthetic (Plus Jakarta Sans, JetBrains Mono)
- **Image Validation**: Two-layer guardrail (client-side pixel checks + server-side MobileNetV2)
- **Dataset**: Kermany Chest X-ray (Kaggle) — [Link](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)

## Accepted Image Types

| Accepted | Rejected |
|----------|----------|
| Chest PA / AP X-ray | Colored photographs |
| Grayscale radiograph | CT / MRI scans |
| | Non-medical images |
| | Non-lung X-rays (hand, knee, skull) |

## Research Documentation

See `PneumoScan_AI_Research_Documentation.pdf` for detailed methodology, training configuration, confusion matrices, and references.

## License

For research and academic purposes only. Not intended for clinical diagnosis.

## Disclaimer

This system is intended for clinical decision support only and does not constitute a medical diagnosis. All results must be reviewed and confirmed by a qualified radiologist or healthcare professional.
