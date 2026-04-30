import os
"""
Configuration for AI Engine
"""

# Model configuration
INPUT_SIZE = 224
NORMALIZE_MEAN = [0.485, 0.456, 0.406]
NORMALIZE_STD = [0.229, 0.224, 0.225]

# Image preprocessing
SUPPORTED_EXTENSIONS = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp']
SUPPORTED_MIME_TYPES = [
    'image/jpeg', 'image/png', 'image/webp',
    'image/bmp', 'image/tiff', 'image/gif'
]

# RabbitMQ configuration
RABBITMQ_HOST = os.getenv('RABBITMQ_HOST', 'rabbitmq')
RABBITMQ_PORT = int(os.getenv('RABBITMQ_PORT', 5672))
RABBITMQ_USER = os.getenv('RABBITMQ_USER', 'guest')
RABBITMQ_PASSWORD = os.getenv('RABBITMQ_PASSWORD', 'guest')
RABBITMQ_QUEUE = os.getenv('RABBITMQ_QUEUE', 'image_analysis_queue')

# Consul configuration
CONSUL_HOST = os.getenv('CONSUL_HOST', 'consul')
CONSUL_PORT = int(os.getenv('CONSUL_PORT', 8500))
SERVICE_NAME = 'ai-service'
SERVICE_PORT = int(os.getenv('AI_SERVICE_PORT', 8004))

# Model paths
MODEL_DIR = os.path.join(os.path.dirname(__file__), 'models')
MODEL_FILENAME = 'vgg16_ela_best.h5'
MODEL_PATH = os.path.join(MODEL_DIR, MODEL_FILENAME)