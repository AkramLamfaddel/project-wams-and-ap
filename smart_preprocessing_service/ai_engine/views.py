"""
AI Analysis API Endpoints
"""

import time
import logging
import mimetypes
from rest_framework.decorators import api_view, permission_classes, parser_classes
from rest_framework.permissions import AllowAny
from rest_framework.parsers import MultiPartParser
from rest_framework.response import Response

from .preprocessing import preprocess_image, get_image_info
from .model_loader import predict, load_model, get_model_status
from . import config

logger = logging.getLogger(__name__)


@api_view(['POST'])
@permission_classes([AllowAny])
@parser_classes([MultiPartParser])
def analyze_image(request):
    """
    Analyze image for manipulation detection
    """
    image_file = request.FILES.get('image')
    # Changer la valeur par défaut de 'false' à 'true'
    use_ela = request.GET.get('ela', 'true').lower() == 'true'  # ← ICI

    if not image_file:
        return Response(
            {'error': 'No image file provided (field: image)'},
            status=400
        )

    # Validate file type
    content_type = image_file.content_type
    if not content_type or content_type == 'application/octet-stream':
        content_type = mimetypes.guess_type(image_file.name)[0] or ''

    if content_type not in config.SUPPORTED_MIME_TYPES:
        return Response(
            {'error': f'Unsupported image type: {content_type}'},
            status=400
        )

    try:
        start_time = time.time()

        # Get image info
        image_info = get_image_info(image_file)
        image_file.seek(0)

        # Preprocess image - utiliser ELA si demandé
        if use_ela:
            from .preprocessing import preprocess_image_ela  # Import ici pour éviter circular
            preprocessed = preprocess_image_ela(image_file)
        else:
            preprocessed = preprocess_image(image_file)

        # Make prediction
        result = predict(preprocessed)

        processing_time = round(time.time() - start_time, 3)

        response = {
            "success": True,
            "is_modified": result["is_modified"],
            "confidence": result["confidence"],
            "class_name": result["class_name"],
            "probabilities": result["probabilities"],
            "model": result.get("model", "vgg16_ela"),
            "mock": result.get("mock", False),
            "image_info": image_info,
            "processing_time_seconds": processing_time,
            "ela_enabled": use_ela
        }

        if "error" in result:
            response["error"] = result["error"]

        logger.info(
            f"Analysis complete: {result['class_name']} "
            f"(confidence: {result['confidence']}) in {processing_time}s"
        )

        return Response(response)

    except Exception as e:
        logger.error(f"Analysis failed: {str(e)}", exc_info=True)
        return Response(
            {
                "success": False,
                "error": str(e)
            },
            status=500
        )


@api_view(['GET'])
@permission_classes([AllowAny])
def health_check(request):
    """Service health check"""
    model_status = get_model_status()
    return Response({
        "status": "healthy",
        "service": "ai-service",
        "model_loaded": model_status["model_loaded"],
        "mock_mode": model_status["mock_mode"]
    })


@api_view(['GET'])
@permission_classes([AllowAny])
def model_status(request):
    """Get model status endpoint"""
    return Response(get_model_status())


@api_view(['POST'])
@permission_classes([AllowAny])
def reload_model(request):
    """Reload the model (admin endpoint)"""
    try:
        status = load_model()
        return Response({
            "success": True,
            "message": "Model reloaded",
            "status": status
        })
    except Exception as e:
        return Response({
            "success": False,
            "error": str(e)
        }, status=500)