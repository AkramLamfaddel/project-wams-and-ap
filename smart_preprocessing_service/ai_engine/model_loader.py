"""
Model loader for VGG16 ELA model
"""

import os
import logging
import numpy as np
from tensorflow.keras.models import load_model as keras_load_model

logger = logging.getLogger(__name__)

MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "vgg16_ela_best.h5")

model = None
MODEL_LOADED = False


def load_model():
    """Load the Keras model"""
    global model, MODEL_LOADED

    try:
        if not os.path.exists(MODEL_PATH):
            logger.warning(f"Model file not found at {MODEL_PATH} → MOCK mode")
            # Liste des fichiers dans le dossier models
            models_dir = os.path.dirname(MODEL_PATH)
            if os.path.exists(models_dir):
                files = os.listdir(models_dir)
                logger.info(f"Files in models directory: {files}")
            else:
                logger.error(f"Models directory does not exist: {models_dir}")
            MODEL_LOADED = False
            return get_model_status()

        logger.info(f"Loading model from {MODEL_PATH}")
        logger.info(f"File size: {os.path.getsize(MODEL_PATH)} bytes")
        
        model = keras_load_model(MODEL_PATH)
        MODEL_LOADED = True

        logger.info("Keras model loaded successfully from VGG16 ELA")
        return get_model_status()

    except Exception as e:
        logger.error(f"Failed to load model: {e}", exc_info=True)
        MODEL_LOADED = False
        return get_model_status()

def get_model_status():
    """Get current model status"""
    return {
        "model_loaded": MODEL_LOADED,
        "model_path": MODEL_PATH if os.path.exists(MODEL_PATH) else None,
        "model_type": "vgg16_ela",
        "mock_mode": not MODEL_LOADED
    }


def predict(preprocessed_image, threshold=0.5):
    """
    Make prediction on preprocessed image
    """
    try:
        if not MODEL_LOADED:
            logger.warning("Using mock prediction (model not loaded)")
            return {
                "is_modified": False,
                "confidence": 1.0,
                "class_name": "REAL",
                "probabilities": {"REAL": 1.0, "FAKE": 0.0},
                "model": "vgg16_ela_mock",
                "mock": True
            }

        # Make prediction
        predictions = model.predict(preprocessed_image, verbose=0)
        
        # AJOUTEZ CE LOG POUR DEBUG :
        logger.info(f"=== PREDICTION DEBUG ===")
        logger.info(f"Predictions type: {type(predictions)}")
        logger.info(f"Predictions: {predictions}")
        logger.info(f"Raw predictions shape: {predictions.shape}")
        logger.info(f"Raw predictions value: {predictions}")
        
        predictions = predictions[0]  # Enlève la dimension batch
        
        # Debug plus détaillé
        if hasattr(predictions, 'shape'):
            logger.info(f"Predictions after squeeze: shape={predictions.shape}, values={predictions}")
        
        # Cas 1: Sortie scalaire (1 neurone de sortie)
        if np.isscalar(predictions) or predictions.shape == ():
            pred_value = float(predictions)
            is_modified = pred_value > threshold
            confidence = pred_value if is_modified else 1 - pred_value
            
            return {
                "is_modified": is_modified,
                "confidence": float(confidence),
                "class_name": "FAKE" if is_modified else "REAL",
                "probabilities": {
                    "REAL": float(1 - pred_value),
                    "FAKE": float(pred_value)
                },
                "model": "vgg16_ela",
                "mock": False,
                "raw_probability": round(pred_value, 4)
            }
        
        # Cas 2: 2 neurones de sortie (softmax)
        elif len(predictions) == 2:
            prob_fake = float(predictions[1])
            prob_real = float(predictions[0])
            is_modified = prob_fake > threshold
            
            return {
                "is_modified": is_modified,
                "confidence": float(prob_fake if is_modified else prob_real),
                "class_name": "FAKE" if is_modified else "REAL",
                "probabilities": {
                    "REAL": prob_real,
                    "FAKE": prob_fake
                },
                "model": "vgg16_ela",
                "mock": False,
                "raw_probability": round(prob_fake, 4)
            }
        
        # Cas 3: 1 neurone mais format différent
        else:
            pred_value = float(predictions[0]) if len(predictions) > 0 else 0.5
            is_modified = pred_value > threshold
            
            return {
                "is_modified": is_modified,
                "confidence": 1.0,
                "class_name": "FAKE" if is_modified else "REAL",
                "probabilities": {
                    "REAL": 1.0 if not is_modified else 0.0,
                    "FAKE": 1.0 if is_modified else 0.0
                },
                "model": "vgg16_ela",
                "mock": False,
                "raw_probability": round(pred_value, 4)
            }

    except Exception as e:
        logger.error(f"Prediction error: {e}", exc_info=True)
        return {
            "is_modified": False,
            "confidence": 0.0,
            "class_name": "ERROR",
            "probabilities": {},
            "model": "error",
            "mock": True,
            "error": str(e)
        }