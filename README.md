# 🎨 Neural Style Studio

AI-powered artistic style transfer application that transforms photos into stunning artworks using neural style transfer with **VGG19** (Gatys method), **AdaIN** (fast feed-forward), and **EfficientNet-B3** art style classification.

## ✨ Features

- **Dual Transfer Methods** — Quality mode (VGG19/Gatys) and Fast mode (AdaIN, instant results)
- **Art Style Classification** — EfficientNet-B3 trained on WikiArt (24 art styles, 60.1% accuracy)
- **10 Preset Art Styles** — Starry Night, Guernica, Water Lilies, Studio Ghibli, The Great Wave, Pop Art, Watercolor, Composition VIII, Mona Lisa, The Scream
- **Custom Style Upload** — Use any image as a style reference
- **Fine-tune Parameters** — Content weight, style weight (log scale), resolution (256–1024), iterations, TV smoothness, color preservation
- **Real-time Progress** — Live iteration tracking with elapsed time
- **Before/After Comparison** — Interactive slider and side-by-side views
- **Dark/Light Theme** — Persistent theme toggle
- **Gallery** — History of recent creations stored locally
- **🐳 Docker Ready** — One-command deployment with Docker Compose

## 🏗️ Tech Stack

| Layer | Technology |
|-------|-----------|
| **Frontend** | React 19, Vite 6, TailwindCSS 4, Zustand, Motion |
| **Backend** | Python 3.11+, Flask 3, PyTorch 2+ |
| **Style Transfer** | VGG19 (Gatys optimization) + AdaIN (feed-forward) |
| **Classification** | EfficientNet-B3 (fine-tuned on WikiArt, 24 classes) |
| **Deployment** | Docker, Docker Compose, Nginx |

---

## 🚀 Quick Start

### Option 1: Docker (Recommended — runs anywhere)

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/Fine-Tuned-Style-transfer-for-Art-Images.git
cd Fine-Tuned-Style-transfer-for-Art-Images

# Build and run with one command
docker compose up --build

# Open http://localhost:8080
```

### Option 2: Manual Setup

#### Backend

```bash
cd backend

# Create virtual environment
python -m venv .venv

# Activate (Windows)
.venv\Scripts\activate
# Activate (Linux/macOS)
# source .venv/bin/activate

# Install dependencies (CPU)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# Start backend
python app.py
# → http://localhost:5000
```

#### Frontend

```bash
cd frontend
npm install
npm run dev
# → http://localhost:3000
```

> **Note:** Both servers must run simultaneously. The frontend proxies API requests to the backend.

---

## 🐳 Docker Deployment

### Architecture

```
┌─────────────────────────────────────────────┐
│              Docker Network                  │
│                                              │
│  ┌────────────┐      ┌──────────────────┐   │
│  │  Frontend   │ ───▶ │  Backend          │   │
│  │  (Nginx)    │ /api │  (Flask+PyTorch)  │   │
│  │  :8080      │      │  :5000            │   │
│  └────────────┘      └──────────────────┘   │
│       ▲                       ▲              │
└───────│───────────────────────│──────────────┘
        │                       │
   User Browser          Model Checkpoints
                        (mounted from host)
```

### Commands

```bash
# Build and start
docker compose up --build

# Run in background
docker compose up -d --build

# View logs
docker compose logs -f

# Stop
docker compose down

# Stop and clear all data
docker compose down -v
```

### URLs

| URL | Service |
|-----|---------|
| `http://localhost:8080` | **Main App (Frontend)** |
| `http://localhost:5000/health` | Backend Health Check |
| `http://localhost:5000/api/models/status` | Available Models |

---

## ⚡ How the Iterations Work

The **Gatys method** is an optimization-based algorithm:

1. Your **content image** passes through VGG19 → extracts structural features
2. The **style image** passes through VGG19 → extracts texture/pattern features  
3. An **output image** is iteratively optimized to match both (default: 150 iterations)

| Resolution | Iterations | CPU Time | GPU Time |
|-----------|-----------|----------|----------|
| 256px | 150 | ~3-5 min | ~10-20 sec |
| 512px | 150 | ~10-20 min | ~30-60 sec |
| 256px | 300 | ~6-10 min | ~20-40 sec |

> **Tip:** Start with 256px/150 iterations for a quick preview, then increase for the final result.

---

## 📡 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | Server health + device info |
| `POST` | `/api/upload/content` | Upload content image |
| `POST` | `/api/upload/style` | Upload custom style image |
| `GET` | `/api/styles/presets` | List preset styles |
| `GET` | `/api/styles/presets/:id/thumbnail` | Get preset thumbnail |
| `POST` | `/api/transfer` | Start style transfer task |
| `GET` | `/api/transfer/:id/status` | Poll task progress |
| `GET` | `/api/results/:id` | Download result image |
| `POST` | `/api/transfer/:id/cancel` | Cancel running task |
| `GET` | `/api/models/status` | Check available models |
| `POST` | `/api/classify` | Classify image art style |
| `GET` | `/api/classify/:id` | Classify uploaded image |

## ⚙️ Configuration

Key settings in `backend/config.py`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `DEFAULT_NUM_ITERATIONS` | 150 | Optimization iterations |
| `DEFAULT_IMAGE_SIZE` | 256 | Default output resolution |
| `DEFAULT_STYLE_WEIGHT` | 1×10⁶ | Style loss weight |
| `DEFAULT_CONTENT_WEIGHT` | 1.0 | Content loss weight |
| `DEFAULT_TV_WEIGHT` | 1×10⁻³ | Total variation weight |
| `MAX_CONCURRENT_TASKS` | 2 | Parallel transfer limit |
| `MAX_UPLOAD_SIZE_MB` | 20 | Upload file size limit |

## 📁 Project Structure

```
├── docker-compose.yml           # One-command Docker deployment
├── backend/
│   ├── Dockerfile               # Backend container
│   ├── app.py                   # Flask factory
│   ├── config.py                # All configuration
│   ├── requirements.txt
│   ├── api/                     # REST endpoints + schemas
│   ├── core/                    # ML models + style transfer logic
│   │   ├── model.py             # VGG19 builder
│   │   ├── style_transfer.py    # Gatys orchestrator
│   │   ├── adain_transfer.py    # Fast AdaIN transfer
│   │   ├── art_classifier.py    # EfficientNet-B3
│   │   ├── optimizer.py         # LBFGS loop
│   │   └── losses.py            # Content + Style losses
│   ├── styles/presets/          # 10 preset art styles
│   ├── tasks/                   # Async task management
│   └── training/checkpoints/    # Model weights
├── frontend/
│   ├── Dockerfile               # Frontend container (multi-stage)
│   ├── nginx.conf               # Nginx reverse proxy config
│   ├── package.json
│   ├── vite.config.js
│   └── src/
│       ├── App.jsx
│       ├── api/                 # Axios client
│       ├── components/          # UI components
│       ├── store/               # Zustand state
│       └── utils/               # Constants + formatters
```

## 📄 License

This project is for educational and research purposes.
