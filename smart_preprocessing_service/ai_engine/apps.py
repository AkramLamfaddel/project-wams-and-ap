from django.apps import AppConfig
import os

class AiEngineConfig(AppConfig):
    default_auto_field = 'django.db.models.BigAutoField'
    name = 'ai_engine'

    def ready(self):
        """Register with Consul when Django starts and load the AI model."""
        if os.environ.get('RUN_MAIN') == 'true' or not os.environ.get('SERVER_SOFTWARE'):
            try:
                from .model_loader import load_model
                load_model()
            except Exception as e:
                import logging
                logging.getLogger(__name__).error(f"Error loading model in ready: {e}")

        if os.environ.get('CONSUL_HOST'):
            try:
                from .consul_client import register_service
                register_service()
            except Exception:
                pass
