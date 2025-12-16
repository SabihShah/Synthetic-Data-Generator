# Synthetic Dataset Generator - Quick Start Guide

## 📁 Project Structure

```
synthetic-dataset-generator/
├── config.yaml                  # Configuration file
├── requirements.txt             # Python dependencies
├── prompt_generator.py          # Generates diverse prompts
├── image_generator.py           # Stable Diffusion image generation
├── sam_labeler.py              # Auto-labeling with SAM
├── pipeline.py                  # Complete pipeline
├── sam_vit_h_4b8939.pth        # SAM model weights (download)
└── synthetic_dataset/           # Output directory
    ├── images/                  # Generated images
    ├── labels/                  # YOLO format labels
    ├── metadata/                # Individual metadata
    ├── dataset_metadata.json    # Combined metadata
    └── dataset_summary.json     # Statistics
```

## 🚀 Quick Start

### Step 1: Setup Environment

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Download SAM model weights
wget https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth
# Or download manually from: https://github.com/facebookresearch/segment-anything#model-checkpoints
```

### Step 2: Test Individual Components

```bash
# Test prompt generation
python prompt_generator.py

# Test image generation (generates 1 test image)
python image_generator.py

# Test SAM labeling (labels the test image)
python sam_labeler.py
```

### Step 3: Generate Dataset

```bash
# Generate 10 images (for testing)
python pipeline.py

# For full dataset, edit config.yaml and set:
# generation:
#   num_images: 1000  # or your desired number
```

## ⚙️ Configuration

Edit `config.yaml` to customize:

- **Number of images**: `generation.num_images`
- **Image size**: `generation.image_size`
- **Scenes**: Add/remove indoor/outdoor locations
- **Objects**: Add/remove object types
- **Weather conditions**: Customize lighting/weather

## 📊 Output Format

### Images
- Format: JPG
- Location: `synthetic_dataset/images/`
- Naming: `image_000001.jpg`, `image_000002.jpg`, ...

### Labels (YOLO Format)
- Format: TXT files
- Location: `synthetic_dataset/labels/`
- Format: `class_id x_center y_center width height` (normalized 0-1)
- Example:
  ```
  0 0.512345 0.423456 0.234567 0.345678
  0 0.712345 0.623456 0.134567 0.245678
  ```

### Metadata
- Individual: `synthetic_dataset/metadata/metadata_000001.json`
- Combined: `synthetic_dataset/dataset_metadata.json`
- Summary: `synthetic_dataset/dataset_summary.json`

## 🎯 Using Generated Dataset

### With YOLOv8

```python
from ultralytics import YOLO

# Create dataset.yaml
# train: synthetic_dataset/images
# val: synthetic_dataset/images
# nc: 1  # number of classes
# names: ['object']

# Train model
model = YOLO('yolov8n.pt')
results = model.train(
    data='dataset.yaml',
    epochs=100,
    imgsz=512
)
```

## 🔧 Troubleshooting

### Out of Memory Error
- Reduce `generation.image_size` in config.yaml
- Lower `generation.batch_size`
- Use smaller SD model

### Poor Label Quality
- Adjust SAM parameters in `sam_labeler.py`
- Increase `min_mask_region_area` for fewer small objects
- Decrease for more objects

### Low Diversity
- Add more scene types in config.yaml
- Add more objects
- Increase weather/lighting variations

## 📈 Scaling Up

1. **Start Small**: Generate 10-50 images first
2. **Validate Quality**: Check images and labels manually
3. **Iterate**: Adjust prompts and config
4. **Scale**: Generate 1000+ images once satisfied

## 💡 Tips

- Use GPU for faster generation (10-20x speedup)
- Generate in batches to avoid memory issues
- Backup dataset regularly
- Track which prompts work best
- Mix synthetic with real data for best results

## 🎨 Customization Examples

### Adding New Objects
```yaml
objects:
  - "security camera"
  - "fence"
  - "gate"
  - "window"
```

### Adding New Scenes
```yaml
scenes:
  indoor:
    - "warehouse"
    - "corridor"
  outdoor:
    - "rooftop"
    - "alley"
```

### Changing Output Format
Currently supports YOLO format. To add COCO format, modify `sam_labeler.py` to include additional export function.