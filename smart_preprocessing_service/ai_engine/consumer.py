"""
RabbitMQ Consumer for async image processing
"""

import json
import base64
import logging
import pika
import threading
from django.conf import settings
from .model_loader import predict
from .preprocessing import preprocess_image

logger = logging.getLogger(__name__)


class ImageAnalysisConsumer:
    """RabbitMQ consumer for image analysis"""

    def __init__(self):
        self.connection = None
        self.channel = None
        self.should_stop = False

    def connect(self):
        """Establish connection to RabbitMQ"""
        try:
            credentials = pika.PlainCredentials(
                settings.RABBITMQ_USER,
                settings.RABBITMQ_PASSWORD
            )
            parameters = pika.ConnectionParameters(
                host=settings.RABBITMQ_HOST,
                port=settings.RABBITMQ_PORT,
                credentials=credentials,
                heartbeat=600,
                blocked_connection_timeout=300
            )
            self.connection = pika.BlockingConnection(parameters)
            self.channel = self.connection.channel()
            
            # Declare queue
            self.channel.queue_declare(
                queue=settings.RABBITMQ_QUEUE,
                durable=True
            )
            
            logger.info(f"Connected to RabbitMQ: {settings.RABBITMQ_HOST}")
            return True
        except Exception as e:
            logger.error(f"Failed to connect to RabbitMQ: {e}")
            return False

    def callback(self, ch, method, properties, body):
        """Process incoming messages"""
        try:
            data = json.loads(body)
            logger.info(f"Received message: {data.get('message_id', 'unknown')}")
            
            # Extract image data
            if 'image_base64' in data:
                image_bytes = base64.b64decode(data['image_base64'])
            elif 'image_url' in data:
                import requests
                response = requests.get(data['image_url'])
                image_bytes = response.content
            else:
                logger.error("No image data in message")
                ch.basic_ack(delivery_tag=method.delivery_tag)
                return
            
            # Preprocess and predict
            preprocessed = preprocess_image(image_bytes)
            result = predict(preprocessed)
            
            # Here you would send result back via another queue or HTTP callback
            logger.info(f"Prediction result: {result['class_name']} - {result['confidence']}")
            
            # Acknowledge message
            ch.basic_ack(delivery_tag=method.delivery_tag)
            
        except Exception as e:
            logger.error(f"Error processing message: {e}")
            ch.basic_nack(delivery_tag=method.delivery_tag, requeue=False)

    def start_consuming(self):
        """Start consuming messages"""
        if not self.connect():
            logger.error("Could not start consumer")
            return
        
        self.channel.basic_qos(prefetch_count=1)
        self.channel.basic_consume(
            queue=settings.RABBITMQ_QUEUE,
            on_message_callback=self.callback
        )
        
        logger.info("Started consuming messages")
        try:
            self.channel.start_consuming()
        except KeyboardInterrupt:
            self.stop()
        except Exception as e:
            logger.error(f"Consumer error: {e}")
            self.stop()

    def stop(self):
        """Stop consumer"""
        logger.info("Stopping consumer...")
        self.should_stop = True
        if self.channel and self.channel.is_open:
            self.channel.stop_consuming()
        if self.connection and self.connection.is_open:
            self.connection.close()


# Global consumer instance
consumer = ImageAnalysisConsumer()


def start_consumer():
    """Start consumer in separate thread"""
    thread = threading.Thread(target=consumer.start_consuming, daemon=True)
    thread.start()
    return thread