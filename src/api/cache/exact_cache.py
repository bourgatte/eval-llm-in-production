"""
Exact Cache Implementation

This module provides exact cache functionality using MD5 hashing for fast lookup
of identical prompts. It's designed to be lightweight and fast, handling only
exact matches (similarity = 1.0).

The cache uses Qdrant as the storage backend but with a simplified approach:
- Uses MD5 hash of the prompt as the cache key
- Stores exact responses with metadata
- No embedding computation needed
"""

import hashlib
import json
import time
import logging
from typing import Dict, Any, Optional, Tuple
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct

logger = logging.getLogger(__name__)

# Vector dimensions to match TEI embedding model (all-MiniLM-L6-v2)
VECTOR_DIMENSIONS = 384


class ExactCache:
    """Exact cache implementation using Qdrant for storage"""
    
    def __init__(
        self,
        qdrant_url: str = "http://localhost:6333",
        ttl_seconds: int = 1800,
    ):
        self.qdrant_client = QdrantClient(url=qdrant_url)
        self.ttl = ttl_seconds
        self.collection_name = "exact_cache"
        # Passe à True dès que la collection est confirmée présente.
        self._collection_prete = False
        self._init_collection()
    
    def _init_collection(self):
        """Initialise la collection Qdrant du cache exact.

        N'interrompt volontairement pas le démarrage si Qdrant est
        injoignable : le cache est une optimisation, pas une dépendance
        vitale. Sans cette tolérance, un Qdrant momentanément absent
        empêcherait l'API de démarrer, et `/health/detailed` ne pourrait
        jamais signaler la panne puisque l'application ne tournerait pas.

        La collection est retentée à la première utilisation du cache.
        """
        try:
            collections = self.qdrant_client.get_collections()
            noms = [c.name for c in collections.collections]

            if self.collection_name not in noms:
                # Dimensions alignées sur le modèle d'embeddings TEI
                # (all-MiniLM-L6-v2).
                self.qdrant_client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=VectorParams(
                        size=VECTOR_DIMENSIONS,
                        distance=Distance.COSINE,
                    ),
                )
                logger.info(f"Collection de cache créée : {self.collection_name}")

            self._collection_prete = True

        except Exception as e:
            self._collection_prete = False
            logger.warning(
                f"Cache Qdrant indisponible au démarrage ({e}). "
                "L'API démarre sans cache ; nouvelle tentative à la première "
                "utilisation."
            )

    def _assurer_collection(self) -> bool:
        """S'assure que la collection existe, en retentant si nécessaire."""
        if getattr(self, "_collection_prete", False):
            return True
        self._init_collection()
        return getattr(self, "_collection_prete", False)
    
    def _hash_prompt(self, prompt: str, model: str, **kwargs) -> str:
        """Create MD5 hash of prompt, model and parameters"""
        # Create a consistent hash key
        hash_data = f"{prompt}|{model}"
        for key, value in sorted(kwargs.items()):
            hash_data += f"|{key}:{value}"
        return hashlib.md5(hash_data.encode()).hexdigest()
    
    def _is_expired(self, timestamp: float) -> bool:
        """Check if cache entry is expired"""
        return time.time() - timestamp > self.ttl
    
    def get(self, prompt: str, model: str, **kwargs) -> Optional[Dict[str, Any]]:
        """
        Get cached response for exact prompt match
        Returns response dict or None
        """
        if not self._assurer_collection():
            return None

        try:
            # Create hash key
            cache_key = self._hash_prompt(prompt, model, **kwargs)

            # Try to retrieve from Qdrant
            result = self.qdrant_client.retrieve(
                collection_name=self.collection_name,
                ids=[cache_key]
            )
            
            if result:
                payload = result[0].payload
                
                # Check TTL
                if self._is_expired(payload.get("timestamp", 0)):
                    # Delete expired entry
                    self.qdrant_client.delete(
                        collection_name=self.collection_name,
                        points_selector=[cache_key]
                    )
                    return None
                
                # Check model compatibility
                if payload.get("model") != model:
                    return None
                
                logger.info(f"Exact cache hit for prompt: {prompt[:50]}...")
                return payload.get("response")
            
            return None
            
        except Exception as e:
            logger.error(f"Error getting exact cache: {e}")
            return None
    
    def set(self, prompt: str, model: str, response: Dict[str, Any], **kwargs) -> bool:
        """
        Store response in exact cache
        """
        if not self._assurer_collection():
            return False

        try:
            # Create hash key
            cache_key = self._hash_prompt(prompt, model, **kwargs)

            # Create point with zero vector to match collection configuration
            point = PointStruct(
                id=cache_key,
                vector=[0.0] * VECTOR_DIMENSIONS,  # Zero vector matching TEI embedding dimensions
                payload={
                    "prompt": prompt,
                    "model": model,
                    "response": response,
                    "timestamp": time.time(),
                    "parameters": kwargs
                }
            )
            
            # Store in Qdrant
            self.qdrant_client.upsert(
                collection_name=self.collection_name,
                points=[point]
            )
            
            logger.info(f"Stored exact cache for prompt: {prompt[:50]}...")
            return True
            
        except Exception as e:
            logger.error(f"Error setting exact cache: {e}")
            return False
    
    def clear(self) -> bool:
        """
        Clear exact cache collection
        """
        try:
            self.qdrant_client.delete_collection(self.collection_name)
            logger.info(f"Cleared exact cache collection: {self.collection_name}")
            self._init_collection()
            return True
        except Exception as e:
            logger.error(f"Error clearing exact cache: {e}")
            return False
    
    def clear_cache(self, cache_type: str = "all") -> bool:
        """
        Clear cache collections.
        
        Args:
            cache_type: Type of cache to clear ("exact", "semantic", or "all")
                        For exact cache, only "exact" and "all" are supported
        
        Returns:
            bool: True if successful, False otherwise
        """
        try:
            if cache_type in ["exact", "all"]:
                self.qdrant_client.delete_collection(self.collection_name)
                logger.info(f"Cleared exact cache collection: {self.collection_name}")
                self._init_collection()
                return True
            elif cache_type == "semantic":
                # For semantic cache, we don't manage it here
                logger.info("Semantic cache is managed by LiteLLM, not clearing locally")
                return True
            else:
                logger.warning(f"Unknown cache type: {cache_type}")
                return False
        except Exception as e:
            logger.error(f"Error clearing cache: {e}")
            return False
    
    def close(self) -> None:
        """Ferme la connexion Qdrant (exercice 2 : arrêt gracieux).

        Sans cet appel, les connexions restent ouvertes côté serveur à chaque
        redémarrage de l'API, ce qui finit par épuiser le pool de connexions
        de Qdrant.
        """
        try:
            self.qdrant_client.close()
            logger.info("Connexion Qdrant fermée")
        except Exception as e:
            # L'arrêt ne doit jamais échouer à cause d'un cleanup.
            logger.warning(f"Erreur à la fermeture de la connexion Qdrant : {e}")

    def get_cache_stats(self) -> Dict[str, Any]:
        """
        Get cache statistics from Qdrant collection.
        
        Returns:
            Dict containing cache statistics or error info
        """
        try:
            # Get collection info from Qdrant
            collection_info = self.qdrant_client.get_collection(self.collection_name)
            
            # Handle both old and new Qdrant client API versions
            # In newer versions, vectors_count is in collection_info.points_count
            vectors_count = getattr(collection_info, 'vectors_count', None)
            if vectors_count is None:
                vectors_count = getattr(collection_info, 'points_count', 0)
            
            indexed_vectors_count = getattr(collection_info, 'indexed_vectors_count', None)
            if indexed_vectors_count is None:
                indexed_vectors_count = vectors_count
            
            return {
                "collection_name": self.collection_name,
                "vectors_count": vectors_count,
                "indexed_vectors_count": indexed_vectors_count, 
                "points_count": collection_info.points_count,
                "vector_dimensions": VECTOR_DIMENSIONS,
                "ttl_seconds": self.ttl
            }
        except Exception as e:
            logger.error(f"Error getting cache stats: {e}")
            return {"error": str(e)}
