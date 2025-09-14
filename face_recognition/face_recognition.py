import numpy as np
import logging

logger = logging.getLogger(__name__)

class FaceRecognition:
    def __init__(self):
        """Initialize face recognition model"""
        logger.info("Face recognition model initialized")
    
    def get_embedding(self, face):
        """
        Get embedding from a face object
        
        Args:
            face: Face object from detection
            
        Returns:
            numpy array: Face embedding
        """
        try:
            # Check if face has normed_embedding attribute
            if hasattr(face, 'normed_embedding'):
                return face.normed_embedding
            # Check if face has embedding attribute
            elif hasattr(face, 'embedding'):
                return face.embedding
            else:
                logger.error("Face object does not have embedding attribute")
                return None
        except Exception as e:
            logger.error(f"Error getting face embedding: {str(e)}")
            return None
    
    def cosine_similarity(self, embedding1, embedding2):
        """
        Calculate cosine similarity between two embeddings
        
        Args:
            embedding1: First embedding
            embedding2: Second embedding
            
        Returns:
            float: Cosine similarity score
        """
        try:
            if embedding1 is None or embedding2 is None:
                return 0.0
                
            # Ensure both are numpy arrays
            emb1 = np.array(embedding1)
            emb2 = np.array(embedding2)
            
            # Calculate cosine similarity
            dot_product = np.dot(emb1, emb2)
            norm1 = np.linalg.norm(emb1)
            norm2 = np.linalg.norm(emb2)
            
            if norm1 == 0 or norm2 == 0:
                return 0.0
            
            similarity = dot_product / (norm1 * norm2)
            return similarity
            
        except Exception as e:
            logger.error(f"Error calculating cosine similarity: {str(e)}")
            return 0.0