import os
import cv2
import numpy as np
import matplotlib.pyplot as plt


def generate_sample_fingerprint(size=256):
    """Creates a realistic noisy, uneven-lighting test fingerprint if no input file is given."""
    y, x = np.mgrid[-1:1:complex(0, size), -1:1:complex(0, size)]
    r = np.sqrt(x**2 + (y * 0.85) ** 2)
    theta = np.arctan2(y, x)
    phase = 55 * r + 2.2 * np.sin(theta) + 0.8 * np.cos(2 * theta)
    ridges = 0.5 + 0.5 * np.cos(phase)

    mask = np.exp(-((x / 0.62) ** 2 + (y / 0.78) ** 2) ** 3.0)
    illumination = 0.65 + 0.25 * x - 0.15 * y
    img = (1.0 - 0.75 * ridges * mask) * illumination

    rng = np.random.default_rng(42)
    noise = rng.normal(0, 0.055, img.shape)
    img = np.clip(img + noise, 0, 1)
    return (img * 255).astype(np.uint8)


def enhance_fingerprint(gray_img):
    """5-Stage Digital Image Processing Pipeline for Fingerprint Enhancement."""
    # Stage 1: CLAHE (Contrast Limited Adaptive Histogram Equalization)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    contrast_img = clahe.apply(gray_img)

    # Stage 2: Gaussian Smoothing (Noise Suppression)
    denoised = cv2.GaussianBlur(contrast_img, (3, 3), 0)

    # Stage 3: Foreground ROI Segmentation (Local Standard Deviation Masking)
    img_f = denoised.astype(np.float32)
    local_mean = cv2.blur(img_f, (15, 15))
    local_sq_mean = cv2.blur(img_f**2, (15, 15))
    local_std = np.sqrt(np.maximum(local_sq_mean - local_mean**2, 0))
    roi_mask = (local_std > 18).astype(np.uint8) * 255
    roi_mask = cv2.morphologyEx(
        roi_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    )
    roi_mask = cv2.morphologyEx(
        roi_mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    )

    # Stage 4: Multi-Orientation Gabor Filter Bank (8 orientations: 0 to 157.5 deg)
    gabor_responses = []
    for theta in np.arange(0, np.pi, np.pi / 8):
        kernel = cv2.getGaborKernel(
            ksize=(15, 15),
            sigma=2.5,
            theta=theta,
            lambd=7.0,
            gamma=0.5,
            psi=0,
            ktype=cv2.CV_32F,
        )
        filtered = cv2.filter2D(255 - denoised, cv2.CV_32F, kernel)
        gabor_responses.append(filtered)

    gabor_max = np.max(gabor_responses, axis=0)
    gabor_norm = cv2.normalize(gabor_max, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    gabor_enhanced = 255 - gabor_norm

    # Stage 5: Adaptive Gaussian Thresholding + ROI Masking
    binary_ridges = cv2.adaptiveThreshold(
        gabor_enhanced,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        blockSize=13,
        C=3,
    )
    final_ridges = np.where(roi_mask == 255, binary_ridges, 255).astype(np.uint8)

    return contrast_img, gabor_enhanced, final_ridges


if __name__ == "__main__":
    input_path = "fingerprint.png"

    if os.path.exists(input_path):
        gray = cv2.imread(input_path, cv2.IMREAD_GRAYSCALE)
        print(f"Loaded image: {input_path}")
    else:
        gray = generate_sample_fingerprint(256)
        cv2.imwrite("sample_noisy_input.png", gray)
        print("No 'fingerprint.png' found -> Generated 'sample_noisy_input.png' for testing.")

    clahe_out, gabor_out, final_out = enhance_fingerprint(gray)
    cv2.imwrite("enhanced_fingerprint_output.png", final_out)
    print("Saved 'enhanced_fingerprint_output.png' successfully!")

    fig, axes = plt.subplots(1, 4, figsize=(14, 3.8))
    stages = [
        ("1. Raw Noisy Input", gray),
        ("2. CLAHE Contrast", clahe_out),
        ("3. Gabor Ridge Filter", gabor_out),
        ("4. Final Segmented Ridges", final_out),
    ]
    for ax, (title, img) in zip(axes, stages):
        ax.imshow(img, cmap="gray")
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.axis("off")

    plt.tight_layout()
    plt.savefig("fingerprint_comparison.png", dpi=150)
    plt.show()
