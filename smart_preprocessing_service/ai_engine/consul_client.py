"""
Consul Service Discovery Client
"""

import consul
import logging
from django.conf import settings

logger = logging.getLogger(__name__)


class ConsulClient:
    """Consul client for service registration and discovery"""

    def __init__(self):
        self.host = settings.CONSUL_HOST
        self.port = settings.CONSUL_PORT
        self.service_name = settings.SERVICE_NAME
        self.service_port = settings.SERVICE_PORT
        self.consul = None
        self.service_id = None

    def connect(self):
        """Connect to Consul"""
        try:
            self.consul = consul.Consul(host=self.host, port=self.port)
            # Test connection
            self.consul.agent.self()
            logger.info(f"Connected to Consul at {self.host}:{self.port}")
            return True
        except Exception as e:
            logger.error(f"Failed to connect to Consul: {e}")
            return False

    def register_service(self):
        """Register service with Consul"""
        try:
            if not self.consul:
                self.connect()
            
            self.service_id = f"{self.service_name}-{self.service_port}"
            
            self.consul.agent.service.register(
                name=self.service_name,
                service_id=self.service_id,
                port=self.service_port,
                check=consul.Check.http(
                    f"http://localhost:{self.service_port}/ai/health/",
                    interval="10s",
                    timeout="5s",
                    deregister_critical_service_after="30s"
                ),
                tags=["ai", "vgg16", "image-analysis"]
            )
            
            logger.info(f"Registered service {self.service_name} with Consul")
            return True
        except Exception as e:
            logger.error(f"Failed to register service: {e}")
            return False

    def deregister_service(self):
        """Deregister service from Consul"""
        try:
            if self.consul and self.service_id:
                self.consul.agent.service.deregister(self.service_id)
                logger.info(f"Deregistered service {self.service_name}")
        except Exception as e:
            logger.error(f"Failed to deregister service: {e}")

    def get_service(self, service_name):
        """Get service address from Consul"""
        try:
            if not self.consul:
                self.connect()
            
            _, services = self.consul.catalog.service(service_name)
            if services:
                service = services[0]
                return {
                    "host": service["ServiceAddress"] or service["Address"],
                    "port": service["ServicePort"]
                }
        except Exception as e:
            logger.error(f"Failed to get service {service_name}: {e}")
        
        return None


# Global client instance
consul_client = ConsulClient()