"""
Image Preprocessing Pipeline for VGG16 model
"""

from PIL import Image
import numpy as np
import io
import logging
from . import config

logger = logging.getLogger(__name__)


def preprocess_image(image_input):
    """
    Preprocess image for VGG16 model
    
    Args:
        image_input: str (path), bytes, or file-like object
    
    Returns:
        numpy array of shape (1, 224, 224, 3) in NHWC format
    """
    try:
        # 1. Open image
        if isinstance(image_input, str):
            img = Image.open(image_input)
        elif isinstance(image_input, bytes):
            img = Image.open(io.BytesIO(image_input))
        else:
            # Assume file-like object
            img = Image.open(image_input)

        # 2. Convert to RGB
        if img.mode != 'RGB':
            img = img.convert("RGB")

        # 3. Resize to target size
        img = img.resize((config.INPUT_SIZE, config.INPUT_SIZE), Image.Resampling.BILINEAR)

        # 4. Convert to numpy array and normalize to [0, 1]
        arr = np.array(img, dtype=np.float32) / 255.0

        # 5. Apply ImageNet normalization
        mean = np.array(config.NORMALIZE_MEAN, dtype=np.float32)
        std = np.array(config.NORMALIZE_STD, dtype=np.float32)
        arr = (arr - mean) / std

        # 6. Add batch dimension (NHWC format for TensorFlow/Keras)
        arr = np.expand_dims(arr, axis=0)  # Shape: (1, 224, 224, 3)

        logger.debug(f"Image preprocessed successfully, shape: {arr.shape}")
        return arr

    except Exception as e:
        logger.error(f"Preprocessing failed: {e}")
        raise


def preprocess_image_ela(image_input, ela_quality=90):
    """
    Preprocess image with ELA (Error Level Analysis)
    CORRIGÉ : Normalisation [0,1] uniquement (pas ImageNet)
    """
    try:
        # 1. Open original image
        if isinstance(image_input, str):
            img = Image.open(image_input)
        elif isinstance(image_input, bytes):
            img = Image.open(io.BytesIO(image_input))
        else:
            img = Image.open(image_input)

        # 2. Convert to RGB
        if img.mode != 'RGB':
            img = img.convert("RGB")

        # 3. Save to JPEG with specified quality and reload
        import tempfile
        with tempfile.NamedTemporaryFile(suffix='.jpg', delete=True) as tmp:
            img.save(tmp.name, 'JPEG', quality=ela_quality)
            recompressed = Image.open(tmp.name)

        # 4. Compute ELA (difference between original and recompressed)
        original_arr = np.array(img, dtype=np.float32)
        recompressed_arr = np.array(recompressed, dtype=np.float32)
        
        ela_diff = np.abs(original_arr - recompressed_arr)
        
        # Normalize ELA to [0, 255]
        if ela_diff.max() > 0:
            ela_diff = (ela_diff / ela_diff.max()) * 255
        
        ela_img = Image.fromarray(ela_diff.astype(np.uint8))

        # 5. Resize to target size
        ela_img = ela_img.resize((config.INPUT_SIZE, config.INPUT_SIZE), Image.Resampling.BILINEAR)

        # 6. Convert to numpy array and normalize to [0, 1] (comme dans l'entraînement)
        arr = np.array(ela_img, dtype=np.float32) / 255.0

        # 7. NE PAS appliquer ImageNet normalization !
        # Le modèle a été entraîné sur [0,1] uniquement

        # 8. Add batch dimension
        arr = np.expand_dims(arr, axis=0)
        
        # Vérification pour le débogage
        logger.debug(f"ELA preprocessed - shape: {arr.shape}, min: {arr.min():.3f}, max: {arr.max():.3f}, mean: {arr.mean():.3f}")

        return arr

    except Exception as e:
        logger.error(f"ELA preprocessing failed: {e}")
        raise


def get_image_info(image_input):
    """Get image metadata for debugging"""
    try:
        if isinstance(image_input, str):
            img = Image.open(image_input)
        elif isinstance(image_input, bytes):
            img = Image.open(io.BytesIO(image_input))
        else:
            pos = image_input.tell() if hasattr(image_input, 'tell') else 0
            img = Image.open(image_input)
            if hasattr(image_input, 'seek'):
                image_input.seek(pos)

        return {
            "original_width": img.width,
            "original_height": img.height,
            "mode": img.mode,
            "format": img.format,
            "preprocessed_size": f"{config.INPUT_SIZE}x{config.INPUT_SIZE}",
        }
    except Exception as e:
        logger.error(f"Failed to get image info: {e}")
        return {
            "error": str(e),
            "preprocessed_size": f"{config.INPUT_SIZE}x{config.INPUT_SIZE}",
        }