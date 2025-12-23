#!/usr/bin/env python3
"""
AI Photo Stacker - Groups similar photos, stacks them, and picks the best.
Uses GPU acceleration when available. Memory-optimized for large datasets.
"""

import os
import sys
import gc
from pathlib import Path
from dataclasses import dataclass, asdict
from collections import defaultdict
import numpy as np
import cv2
from PIL import Image
import exifread
from datetime import datetime
from skimage.filters import laplace
import torch
from transformers import AutoProcessor, AutoModel
from tqdm import tqdm
import json


@dataclass
class PhotoMetrics:
    """Quality metrics for a photo."""
    path: str
    sharpness: float
    exposure_score: float
    contrast: float
    noise_estimate: float
    overall_score: float = 0.0
    ai_score: float = 0.0
    timestamp: str = None


class PhotoStacker:
    def __init__(self, photos_dir: str, output_dir: str = "output"):
        self.photos_dir = Path(photos_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)

        # Check for GPU
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")
        if self.device.type == "cuda":
            print(f"GPU: {torch.cuda.get_device_name(0)}")
            # Clear GPU memory
            torch.cuda.empty_cache()

        # Load AI model for quality assessment (CLIP for image understanding)
        print("Loading AI model for quality assessment...")
        self.processor = AutoProcessor.from_pretrained("openai/clip-vit-base-patch32")
        self.model = AutoModel.from_pretrained("openai/clip-vit-base-patch32").to(self.device)
        self.model.eval()

        # Quality prompts for CLIP
        self.quality_prompts = [
            "a sharp, well-focused photograph",
            "a blurry, out of focus photograph",
            "a properly exposed photograph",
            "an overexposed or underexposed photograph",
            "a high quality professional photograph",
            "a low quality amateur photograph",
        ]

        # Pre-encode text prompts once
        with torch.no_grad():
            text_inputs = self.processor(
                text=self.quality_prompts,
                return_tensors="pt",
                padding=True
            )
            text_inputs = {k: v.to(self.device) for k, v in text_inputs.items()}
            self.text_embeds = self.model.get_text_features(**text_inputs)
            self.text_embeds = self.text_embeds / self.text_embeds.norm(dim=-1, keepdim=True)

    def get_image_files(self) -> list[Path]:
        """Get all image files from the photos directory."""
        extensions = {'.jpg', '.jpeg', '.png', '.tiff', '.tif', '.bmp'}
        files = []
        for f in self.photos_dir.iterdir():
            if f.suffix.lower() in extensions:
                files.append(f)
        return sorted(files)

    def get_exif_timestamp(self, path: Path) -> str | None:
        """Extract timestamp from EXIF data."""
        try:
            with open(path, 'rb') as f:
                tags = exifread.process_file(f, stop_tag='EXIF DateTimeOriginal', details=False)
                if 'EXIF DateTimeOriginal' in tags:
                    return str(tags['EXIF DateTimeOriginal'])
        except Exception:
            pass
        return None

    def calculate_sharpness(self, gray: np.ndarray) -> float:
        """Calculate sharpness using Laplacian variance."""
        lap = cv2.Laplacian(gray, cv2.CV_64F)
        return float(lap.var())

    def calculate_exposure_score(self, gray: np.ndarray) -> float:
        """Score based on how well the histogram is distributed."""
        hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
        hist = hist.flatten() / hist.sum()

        # Penalize clipping at extremes
        clipped = hist[0] + hist[-1] + hist[1] + hist[-2]

        # Check for good distribution
        mean_brightness = np.mean(gray)
        brightness_score = 1.0 - abs(mean_brightness - 128) / 128

        return float(brightness_score * (1 - min(clipped * 5, 0.5)))

    def calculate_contrast(self, gray: np.ndarray) -> float:
        """Calculate contrast using standard deviation."""
        return float(gray.std() / 128.0)

    def estimate_noise(self, gray: np.ndarray) -> float:
        """Estimate noise level."""
        H, W = gray.shape
        center = gray[H//4:3*H//4, W//4:3*W//4]
        blur = cv2.GaussianBlur(center.astype(np.float32), (5, 5), 0)
        noise = center.astype(np.float32) - blur
        return float(np.std(noise))

    def analyze_photo(self, path: Path) -> PhotoMetrics:
        """Analyze a single photo for quality metrics."""
        img = cv2.imread(str(path))
        if img is None:
            raise ValueError(f"Could not load image: {path}")

        # Resize for faster analysis
        h, w = img.shape[:2]
        scale = min(1.0, 1200 / max(h, w))
        if scale < 1.0:
            img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        sharpness = self.calculate_sharpness(gray)
        exposure = self.calculate_exposure_score(gray)
        contrast = self.calculate_contrast(gray)
        noise = self.estimate_noise(gray)

        timestamp = self.get_exif_timestamp(path)

        del img, gray
        gc.collect()

        return PhotoMetrics(
            path=str(path),
            sharpness=sharpness,
            exposure_score=exposure,
            contrast=contrast,
            noise_estimate=noise,
            timestamp=timestamp
        )

    def compute_ai_score(self, path: Path) -> float:
        """Use CLIP to assess image quality."""
        try:
            image = Image.open(path).convert("RGB")
            image.thumbnail((384, 384), Image.Resampling.LANCZOS)

            inputs = self.processor(images=image, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            with torch.no_grad():
                image_embeds = self.model.get_image_features(**inputs)
                image_embeds = image_embeds / image_embeds.norm(dim=-1, keepdim=True)
                similarities = (image_embeds @ self.text_embeds.T).squeeze().cpu().numpy()

            del inputs, image_embeds
            image.close()

            score = (
                similarities[0] - similarities[1] +
                similarities[2] - similarities[3] +
                similarities[4] - similarities[5]
            ) / 3.0

            return float(score)

        except Exception as e:
            return 0.0

    def compute_histogram(self, path: Path) -> np.ndarray:
        """Compute color histogram for similarity comparison."""
        img = cv2.imread(str(path))
        if img is None:
            return None

        img = cv2.resize(img, (256, 256))

        hist = []
        for i in range(3):
            h = cv2.calcHist([img], [i], None, [64], [0, 256])
            hist.append(h.flatten())

        hist = np.concatenate(hist)
        hist = hist / (hist.sum() + 1e-10)

        del img
        return hist.astype(np.float32)

    def group_similar_photos(self, photos: list[Path], similarity_threshold: float = 0.85) -> list[list[Path]]:
        """Group photos by visual similarity and time proximity."""
        print("Computing histograms for grouping...")
        histograms = {}
        timestamps = {}

        for p in tqdm(photos, desc="Analyzing photos"):
            histograms[p] = self.compute_histogram(p)
            timestamps[p] = self.get_exif_timestamp(p)

        groups = []
        used = set()

        for p in tqdm(photos, desc="Grouping similar photos"):
            if p in used:
                continue

            group = [p]
            used.add(p)
            hist_p = histograms[p]
            time_p = timestamps[p]

            for q in photos:
                if q in used:
                    continue

                hist_q = histograms[q]

                if hist_p is not None and hist_q is not None:
                    similarity = cv2.compareHist(hist_p, hist_q, cv2.HISTCMP_CORREL)

                    time_close = True
                    if time_p and timestamps[q]:
                        try:
                            t1 = datetime.strptime(time_p, '%Y:%m:%d %H:%M:%S')
                            t2 = datetime.strptime(timestamps[q], '%Y:%m:%d %H:%M:%S')
                            time_diff = abs((t1 - t2).total_seconds())
                            time_close = time_diff < 30
                        except:
                            pass

                    if similarity > similarity_threshold and time_close:
                        group.append(q)
                        used.add(q)

            groups.append(group)

        del histograms, timestamps
        gc.collect()

        return groups

    def align_and_stack(self, paths: list[Path], method: str = "median") -> np.ndarray:
        """Align and stack images with memory efficiency."""
        if len(paths) == 1:
            return cv2.imread(str(paths[0]))

        # Load first image as reference
        ref = cv2.imread(str(paths[0]))
        if ref is None:
            return None

        h, w = ref.shape[:2]

        # Limit to max 10 images for memory
        paths = paths[:10]

        # Use smaller size for alignment
        scale = min(1.0, 2000 / max(h, w))
        if scale < 1.0:
            ref_small = cv2.resize(ref, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        else:
            ref_small = ref

        ref_gray = cv2.cvtColor(ref_small, cv2.COLOR_BGR2GRAY)

        # ORB detector
        orb = cv2.ORB_create(nfeatures=500)
        ref_kp, ref_desc = orb.detectAndCompute(ref_gray, None)

        if ref_desc is None:
            # Can't align, just average
            stack = [ref.astype(np.float32)]
            for p in paths[1:]:
                img = cv2.imread(str(p))
                if img is not None:
                    if img.shape[:2] != (h, w):
                        img = cv2.resize(img, (w, h))
                    stack.append(img.astype(np.float32))
            result = np.median(stack, axis=0).astype(np.uint8)
            del stack
            return result

        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

        # Process one image at a time to save memory
        stack = [ref.astype(np.float32)]

        for p in paths[1:]:
            img = cv2.imread(str(p))
            if img is None:
                continue

            if img.shape[:2] != (h, w):
                img = cv2.resize(img, (w, h))

            if scale < 1.0:
                img_small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            else:
                img_small = img

            gray = cv2.cvtColor(img_small, cv2.COLOR_BGR2GRAY)
            kp, desc = orb.detectAndCompute(gray, None)

            if desc is not None and len(kp) >= 4:
                try:
                    matches = bf.match(ref_desc, desc)
                    matches = sorted(matches, key=lambda x: x.distance)[:30]

                    if len(matches) >= 4:
                        src_pts = np.float32([ref_kp[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
                        dst_pts = np.float32([kp[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)

                        # Scale points back to original size
                        if scale < 1.0:
                            src_pts = src_pts / scale
                            dst_pts = dst_pts / scale

                        H, mask = cv2.findHomography(dst_pts, src_pts, cv2.RANSAC, 5.0)

                        if H is not None:
                            img = cv2.warpPerspective(img, H, (w, h))
                except Exception:
                    pass

            stack.append(img.astype(np.float32))
            del img, gray

        if method == "median":
            result = np.median(stack, axis=0)
        else:
            result = np.mean(stack, axis=0)

        del stack, ref, ref_gray, ref_small
        gc.collect()

        return result.astype(np.uint8)

    def pick_best_photo(self, metrics: list[PhotoMetrics]) -> PhotoMetrics:
        """Pick the best photo from a group based on combined metrics."""
        if not metrics:
            return None

        sharpness_vals = [m.sharpness for m in metrics]
        exposure_vals = [m.exposure_score for m in metrics]
        contrast_vals = [m.contrast for m in metrics]
        noise_vals = [m.noise_estimate for m in metrics]
        ai_vals = [m.ai_score for m in metrics]

        def normalize(vals):
            min_v, max_v = min(vals), max(vals)
            if max_v == min_v:
                return [0.5] * len(vals)
            return [(v - min_v) / (max_v - min_v) for v in vals]

        norm_sharp = normalize(sharpness_vals)
        norm_exp = normalize(exposure_vals)
        norm_contrast = normalize(contrast_vals)
        norm_noise = normalize(noise_vals)
        norm_ai = normalize(ai_vals)

        for i, m in enumerate(metrics):
            m.overall_score = (
                0.30 * norm_sharp[i] +
                0.15 * norm_exp[i] +
                0.10 * norm_contrast[i] +
                0.15 * (1 - norm_noise[i]) +
                0.30 * norm_ai[i]
            )

        return max(metrics, key=lambda m: m.overall_score)

    def process(self, similarity_threshold: float = 0.85, stack_method: str = "median", resume: bool = True):
        """Main processing pipeline."""
        print("=" * 60)
        print("AI Photo Stacker")
        print("=" * 60)

        photos = self.get_image_files()
        print(f"\nFound {len(photos)} photos in {self.photos_dir}")

        if not photos:
            print("No photos found!")
            return

        # Load existing results if resuming
        results_path = self.output_dir / "results.json"
        existing_results = []
        processed_groups = set()

        if resume and results_path.exists():
            try:
                with open(results_path) as f:
                    existing_results = json.load(f)
                processed_groups = {r['group'] for r in existing_results}
                print(f"Resuming from {len(existing_results)} already processed groups")
            except:
                pass

        print("\n--- Grouping Similar Photos ---")
        groups = self.group_similar_photos(photos, similarity_threshold)
        print(f"Created {len(groups)} groups")

        picks_dir = self.output_dir / "top_picks"
        stacks_dir = self.output_dir / "stacked"
        picks_dir.mkdir(exist_ok=True)
        stacks_dir.mkdir(exist_ok=True)

        results = existing_results.copy()

        print("\n--- Analyzing and Processing Groups ---")
        for i, group in enumerate(tqdm(groups, desc="Processing groups")):
            group_num = i + 1

            # Skip already processed
            if group_num in processed_groups:
                continue

            # Analyze each photo
            metrics = []
            for p in group:
                try:
                    m = self.analyze_photo(p)
                    m.ai_score = self.compute_ai_score(p)
                    metrics.append(m)
                except Exception as e:
                    pass

            if not metrics:
                continue

            # Pick best
            best = self.pick_best_photo(metrics)

            # Copy best photo
            pick_path = picks_dir / f"pick_{group_num:03d}_{Path(best.path).name}"
            if not pick_path.exists():
                img = cv2.imread(best.path)
                if img is not None:
                    cv2.imwrite(str(pick_path), img)
                    del img

            # Stack if multiple images
            if len(group) > 1:
                stack_path = stacks_dir / f"stack_{group_num:03d}.jpg"
                if not stack_path.exists():
                    stacked = self.align_and_stack(group, method=stack_method)
                    if stacked is not None:
                        cv2.imwrite(str(stack_path), stacked, [cv2.IMWRITE_JPEG_QUALITY, 95])
                        del stacked

            results.append({
                "group": group_num,
                "num_photos": len(group),
                "photos": [str(p) for p in group],
                "best_pick": best.path,
                "score": best.overall_score,
                "metrics": {
                    "sharpness": best.sharpness,
                    "exposure": best.exposure_score,
                    "contrast": best.contrast,
                    "noise": best.noise_estimate,
                    "ai_score": best.ai_score
                }
            })

            # Save progress periodically
            if group_num % 10 == 0:
                with open(results_path, 'w') as f:
                    json.dump(results, f, indent=2)
                gc.collect()
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()

        # Final save
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2)

        # Print summary
        print("\n" + "=" * 60)
        print("SUMMARY")
        print("=" * 60)
        print(f"Total photos processed: {len(photos)}")
        print(f"Groups created: {len(groups)}")
        print(f"Top picks saved to: {picks_dir}")
        print(f"Stacked images saved to: {stacks_dir}")
        print(f"Results saved to: {results_path}")

        # Show top 10 picks by score
        print("\n--- Top 10 Picks by Score ---")
        sorted_results = sorted(results, key=lambda r: r['score'], reverse=True)[:10]
        for r in sorted_results:
            print(f"Group {r['group']}: {Path(r['best_pick']).name} (score: {r['score']:.3f})")


def main():
    import argparse

    parser = argparse.ArgumentParser(description="AI Photo Stacker")
    parser.add_argument("photos_dir", nargs="?", default="./photos", help="Directory containing photos")
    parser.add_argument("-o", "--output", default="output", help="Output directory")
    parser.add_argument("-t", "--threshold", type=float, default=0.85, help="Similarity threshold (0-1)")
    parser.add_argument("-m", "--method", choices=["median", "mean"], default="median", help="Stacking method")
    parser.add_argument("--no-resume", action="store_true", help="Don't resume from previous run")

    args = parser.parse_args()

    stacker = PhotoStacker(args.photos_dir, args.output)
    stacker.process(
        similarity_threshold=args.threshold,
        stack_method=args.method,
        resume=not args.no_resume
    )


if __name__ == "__main__":
    main()
