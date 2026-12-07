# Fingerprint Enhancement System

A 5-stage Digital Image Processing pipeline built in Python (OpenCV & NumPy) to restore low-contrast, unevenly illuminated, and noisy fingerprint images into clean, binarized ridge patterns.

## Processing Pipeline
1. **CLAHE (Contrast Limited Adaptive Histogram Equalization):** Balances uneven local illumination across ridge-valley regions.
2. **Gaussian Filtering:** Suppresses high-frequency sensor and background noise.
3. **Foreground ROI Segmentation:** Uses local standard deviation masking and morphological operations to isolate the fingerprint region from the flat background.
4. **Multi-Orientation Gabor Filter Bank:** Applies 8 directional Gabor kernels (`0°` to `157.5°`) to connect broken ridges and sharpen ridge orientation.
5. **Adaptive Gaussian Thresholding:** Binarizes the enhanced ridges cleanly while preserving ridge continuity.

## Results (4-Stage Output)
![Fingerprint Enhancement Stages](fingerprint_comparison.png)

## How to Run
```bash
pip install opencv-python numpy matplotlib
python fingerprint_enhancement.py
```
