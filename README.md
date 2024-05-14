# Camelyon Patch CNN

Pipeline for patch extraction from Camelyon16 whole-slide images and training a CNN classifier on patches.

## Usage
### 1. Extract patches
```bash
python src/extract_patches.py --wsi data/sample.svs --output data/patches.h5