# AI Photo Stack

A Python tool that automatically groups similar photos, stacks them for noise reduction, and uses AI to pick the best shot from each group.

Perfect for photographers who shoot in burst mode or take multiple shots of the same scene and want to automatically cull their photos.

Totally vibe coded in a weekend to filter 4k photos for my significant other.

## Features

- **Smart Grouping**: Automatically groups similar photos based on visual similarity and capture time
- **AI-Powered Selection**: Uses CLIP (OpenAI's vision model) to assess image quality and pick the best photo
- **Photo Stacking**: Aligns and stacks multiple photos to reduce noise (median blending)
- **Quality Metrics**: Analyzes sharpness, exposure, contrast, and noise levels
- **GPU Acceleration**: Leverages NVIDIA GPUs for faster AI inference
- **Resume Support**: Can resume interrupted processing sessions
- **Memory Optimized**: Handles large photo libraries efficiently

## How It Works

1. **Grouping**: Photos are grouped by visual similarity (color histogram comparison) and time proximity (within 30 seconds)
2. **Analysis**: Each photo is analyzed for:
   - Sharpness (Laplacian variance)
   - Exposure quality (histogram distribution)
   - Contrast (standard deviation)
   - Noise level (high-frequency analysis)
3. **AI Scoring**: CLIP model evaluates overall image quality by comparing against quality descriptors
4. **Stacking**: Images in each group are aligned using ORB feature matching and median-blended
5. **Selection**: A weighted combination of metrics determines the best photo in each group

## Installation

### Prerequisites

- Python 3.11+
- NVIDIA GPU with CUDA support (optional, but recommended)
- [mise](https://mise.jdx.dev/) (optional, for environment management)

### Using uv (Recommended)

```bash
git clone https://github.com/yourusername/ai-photo-stack.git
cd ai-photo-stack

uv sync
uv run python photo_stack.py /path/to/photos
```

### Using pip

```bash
git clone https://github.com/yourusername/ai-photo-stack.git
cd ai-photo-stack

python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

pip install -r requirements.txt
python photo_stack.py /path/to/photos
```

### Using mise

```bash
git clone https://github.com/yourusername/ai-photo-stack.git
cd ai-photo-stack

mise install
mise exec -- uv sync
mise exec -- uv run python photo_stack.py /path/to/photos
```

## Usage

### Basic Usage

```bash
python photo_stack.py /path/to/photos
python photo_stack.py /path/to/photos -o /path/to/output
```

### Options

```
usage: photo_stack.py [-h] [-o OUTPUT] [-t THRESHOLD] [-m {median,mean}] [--no-resume] [photos_dir]

positional arguments:
  photos_dir            Directory containing photos (default: ./photos)

options:
  -h, --help            show this help message and exit
  -o, --output OUTPUT   Output directory (default: output)
  -t, --threshold       Similarity threshold for grouping, 0-1 (default: 0.85)
  -m, --method          Stacking method: median or mean (default: median)
  --no-resume           Don't resume from previous run
```

### Examples

```bash
# Lower similarity threshold (more aggressive grouping)
python photo_stack.py ./photos -t 0.80

# Use mean stacking instead of median
python photo_stack.py ./photos -m mean

# Start fresh (ignore previous progress)
python photo_stack.py ./photos --no-resume
```

## Output

```
output/
├── top_picks/          # Best photo from each group (original quality)
│   ├── pick_001_DSC1234.JPG
│   ├── pick_002_DSC1240.JPG
│   └── ...
├── stacked/            # Noise-reduced stacked images
│   ├── stack_001.jpg
│   ├── stack_002.jpg
│   └── ...
└── results.json        # Detailed metrics and grouping info
```

### Results JSON Structure

```json
{
  "group": 1,
  "num_photos": 5,
  "photos": ["photo1.jpg", "photo2.jpg", "..."],
  "best_pick": "/path/to/best_photo.jpg",
  "score": 0.85,
  "metrics": {
    "sharpness": 1234.56,
    "exposure": 0.78,
    "contrast": 0.45,
    "noise": 12.34,
    "ai_score": 0.82
  }
}
```

## Scoring Weights

| Metric | Weight | Description |
|--------|--------|-------------|
| Sharpness | 30% | Higher Laplacian variance = sharper |
| AI Score | 30% | CLIP-based quality assessment |
| Exposure | 15% | Well-distributed histogram |
| Low Noise | 15% | Lower noise estimate = better |
| Contrast | 10% | Good tonal range |

## Supported Formats

JPEG, PNG, TIFF, BMP

## Performance

Tested with 3,400+ photos on an NVIDIA RTX 3070 Ti:
- Grouping: ~15 minutes
- Processing: ~45 minutes
- Total: ~1 hour

## Requirements

- Python 3.11+
- ~4GB GPU VRAM (for CLIP model)
- ~8GB RAM recommended for large datasets

## Troubleshooting

### Out of Memory

The script automatically limits stacking to 10 images per group and processes images one at a time. Try closing other GPU-intensive applications.

### GPU Not Detected

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

Should print `True` if CUDA is properly configured.

## License

MIT License - see [LICENSE](LICENSE) for details.

## Acknowledgments

- [OpenAI CLIP](https://github.com/openai/CLIP) for the vision model
- [OpenCV](https://opencv.org/) for image processing
- [PyTorch](https://pytorch.org/) for deep learning framework
