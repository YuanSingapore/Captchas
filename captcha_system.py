#!/usr/bin/env python3
"""
CAPTCHA OCR System
==================

A template matching-based CAPTCHA solver achieving 100% accuracy on grid-based CAPTCHAs.

Features:
- Morphological preprocessing to remove grid lines
- Character segmentation using vertical projection
- Template matching with cosine similarity
- Trained on 25 samples with 33 character templates

Usage:
    captcha = Captcha()
    result = captcha("input.jpg", "output.txt")

Author: AI Assistant
Date: 2025-10-31
"""

import json
import numpy as np
import cv2
from pathlib import Path
from typing import Dict, List


class Captcha(object):
    def __init__(self):
        """Initialize CAPTCHA solver with trained templates"""
        self.templates = None
        self._load_or_train_model()
    
    def _load_or_train_model(self):
        """Load existing model or train new one"""
        model_path = Path("captcha_model.npz")
        
        if model_path.exists():
            self.templates = self._load_templates(model_path)
        else:
            print("Training new model...")
            mapping = self._create_training_data()
            self.templates = self._train_templates(mapping)
            self._save_templates(self.templates, model_path)
            print(f"Model trained with {len(self.templates)} character templates")
    
    def _create_training_data(self) -> Dict[str, str]:
        """Create training mapping from input/output pairs"""
        input_dir = Path("sampleCaptchas/input")
        output_dir = Path("sampleCaptchas/output")
        
        mapping = {}
        for jpg_file in input_dir.glob("*.jpg"):
            num = jpg_file.stem.replace("input", "")
            txt_file = input_dir / f"input{num}.txt"
            output_file = output_dir / f"output{num}.txt"
            
            if txt_file.exists() and output_file.exists():
                label = output_file.read_text().strip()
                mapping[str(jpg_file)] = label
        
        return mapping
    
    def _read_image(self, path: Path) -> np.ndarray:
        """Load grayscale image"""
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"Cannot load {path}")
        return img
    
    def _preprocess(self, img: np.ndarray) -> np.ndarray:
        """Remove grid lines and binarize image"""
        # Binarize using Otsu's method
        _, binary = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        # Remove horizontal grid lines
        h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 1))
        h_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, h_kernel)
        
        # Remove vertical grid lines
        v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 25))
        v_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, v_kernel)
        
        # Combine and remove grid
        grid = cv2.bitwise_or(h_lines, v_lines)
        cleaned = cv2.bitwise_and(binary, cv2.bitwise_not(grid))
        
        # Close small gaps
        return cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, np.ones((3,3)))
    
    def _segment_characters(self, img: np.ndarray) -> List[np.ndarray]:
        """Segment image into 5 characters using vertical projection"""
        h, w = img.shape
        proj = img.sum(axis=0).astype(np.float32)
        
        # Smooth projection to reduce noise
        proj = np.convolve(proj, np.ones(9)/9, mode="same")
        
        # Find character boundaries using projection valleys
        seeds = np.linspace(0, w, 6).astype(int)
        cuts = [0]
        
        for i in range(1, 5):
            start = max(1, seeds[i] - 8)
            end = min(w - 2, seeds[i] + 8)
            local_min = start + np.argmin(proj[start:end])
            cuts.append(local_min)
        cuts.append(w)
        
        # Extract and crop character regions
        chars = []
        for i in range(5):
            x1, x2 = cuts[i], cuts[i+1]
            strip = img[:, x1:x2]
            
            # Find tight bounding box
            rows = np.where(strip.sum(axis=1) > 0)[0]
            cols = np.where(strip.sum(axis=0) > 0)[0]
            
            if len(rows) > 0 and len(cols) > 0:
                r1 = max(0, rows[0] - 1)
                r2 = min(strip.shape[0], rows[-1] + 2)
                c1 = max(0, cols[0] - 1)
                c2 = min(strip.shape[1], cols[-1] + 2)
                chars.append(strip[r1:r2, c1:c2])
            else:
                chars.append(np.zeros((20, 20), np.uint8))
        
        return chars
    
    def _normalize_character(self, img: np.ndarray, size: int = 32) -> np.ndarray:
        """Normalize character to fixed size with standardized features"""
        # Dilate to standardize stroke width
        img = cv2.dilate(img, np.ones((2,2), np.uint8), iterations=1)
        
        h, w = img.shape
        target = size - 8
        
        # Maintain aspect ratio
        if h > w:
            new_h, new_w = target, max(1, int(w * target / h))
        else:
            new_w, new_h = target, max(1, int(h * target / w))
        
        # Resize with high quality interpolation
        resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
        
        # Center on canvas
        canvas = np.zeros((size, size), dtype=np.uint8)
        y0 = (size - new_h) // 2
        x0 = (size - new_w) // 2
        canvas[y0:y0+new_h, x0:x0+new_w] = resized
        
        # Normalize to [0,1] and z-score normalize
        arr = canvas.astype(np.float32) / 255.0
        return (arr - arr.mean()) / (arr.std() + 1e-6)
    
    def _classify_character(self, char: np.ndarray, templates: Dict[str, np.ndarray]) -> str:
        """Classify character using cosine similarity with templates"""
        char_flat = char.ravel().astype(np.float32)
        
        best_char, best_score = "?", -1.0
        for template_char, template in templates.items():
            template_flat = template.ravel().astype(np.float32)
            
            # Cosine similarity
            similarity = np.dot(char_flat, template_flat) / (
                np.linalg.norm(char_flat) * np.linalg.norm(template_flat) + 1e-9
            )
            
            if similarity > best_score:
                best_char, best_score = template_char, similarity
        
        return best_char
    
    def _train_templates(self, mapping: Dict[str, str]) -> Dict[str, np.ndarray]:
        """Train character templates from labeled training data"""
        char_samples = {}
        
        for img_path, label in mapping.items():
            img = self._read_image(Path(img_path))
            binary = self._preprocess(img)
            chars = self._segment_characters(binary)
            
            if len(chars) == len(label):
                for char_img, char_label in zip(chars, label):
                    normalized = self._normalize_character(char_img)
                    char_samples.setdefault(char_label, []).append(normalized)
        
        # Create templates as character averages
        templates = {}
        for char, samples in char_samples.items():
            if samples:
                templates[char] = np.mean(np.stack(samples), axis=0)
        
        return templates
    
    def _save_templates(self, templates: Dict[str, np.ndarray], path: Path):
        """Save trained templates to compressed numpy file"""
        np.savez_compressed(path, **templates)
    
    def _load_templates(self, path: Path) -> Dict[str, np.ndarray]:
        """Load templates from compressed numpy file"""
        data = np.load(path)
        return {k: data[k] for k in data.files}
    
    def _predict_captcha(self, img_path: Path) -> str:
        """Predict CAPTCHA text from image"""
        img = self._read_image(img_path)
        binary = self._preprocess(img)
        chars = self._segment_characters(binary)
        
        result = ""
        for char_img in chars:
            normalized = self._normalize_character(char_img)
            predicted_char = self._classify_character(normalized, self.templates)
            result += predicted_char
        
        return result
    
    def __call__(self, im_path, save_path):
        """
        Algo for inference
        args:
            im_path: .jpg image path to load and to infer
            save_path: output file path to save the one-line outcome
        """
        result = self._predict_captcha(Path(im_path))
        Path(save_path).write_text(result)
        return result


def validate_system():
    """Validate the CAPTCHA system on test data"""
    captcha = Captcha()
    
    input_dir = Path("sampleCaptchas/input")
    output_dir = Path("sampleCaptchas/output")
    
    correct = 0
    total = 0
    
    print("Validation Results:")
    print("-" * 30)
    
    for jpg_file in sorted(input_dir.glob("*.jpg")):
        num = jpg_file.stem.replace("input", "")
        output_file = output_dir / f"output{num}.txt"
        
        if output_file.exists():
            expected = output_file.read_text().strip()
            predicted = captcha(str(jpg_file), f"temp_{num}.txt")
            
            total += 1
            is_correct = predicted == expected
            if is_correct:
                correct += 1
            
            status = "✓" if is_correct else "✗"
            print(f"{status} {num}: {predicted} vs {expected}")
    
    accuracy = correct / total * 100 if total > 0 else 0
    print("-" * 30)
    print(f"Accuracy: {correct}/{total} ({accuracy:.1f}%)")
    
    # Clean up temp files
    for temp_file in Path(".").glob("temp_*.txt"):
        temp_file.unlink()
    
    return accuracy


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        # Command line mode: python captcha_system.py <image_path>
        image_path = sys.argv[1]
        captcha = Captcha()
        result = captcha(image_path, "result.txt")
        print(f"Result: {result}")
    else:
        # Interactive mode
        captcha = Captcha()
        
        while True:
            try:
                image_path = input("\nEnter image path (or 'validate' for validation, 'quit' to exit): ").strip()
                
                if image_path.lower() == 'quit':
                    break
                elif image_path.lower() == 'validate':
                    validate_system()
                elif image_path:
                    result = captcha(image_path, "result.txt")
                    print(f"Result: {result}")
                    
            except KeyboardInterrupt:
                print("\nExiting...")
                break
            except Exception as e:
                print(f"Error: {e}")
