import numpy as np
import json
import os
import logging
from datetime import datetime

logger = logging.getLogger(__name__)

class EmbeddingManager:
    def __init__(self, storage_path="data/embeddings.json"):
        """
        Initialize embedding manager
        
        Args:
            storage_path: Path to store embeddings JSON file
        """
        self.storage_path = storage_path
        self.embeddings = {}
        
        # Create data directory if it doesn't exist
        os.makedirs(os.path.dirname(storage_path), exist_ok=True)
        
        # Load existing embeddings
        self.load_embeddings()
        
        logger.info(f"Embedding manager initialized with {len(self.embeddings)} registered faces")
    
    def load_embeddings(self):
        """Load embeddings from storage file"""
        try:
            if os.path.exists(self.storage_path):
                with open(self.storage_path, 'r') as f:
                    self.embeddings = json.load(f)
                logger.info(f"Loaded {len(self.embeddings)} embeddings from {self.storage_path}")
            else:
                logger.info("No existing embeddings found, starting with empty database")
                self.embeddings = {}
        except Exception as e:
            logger.error(f"Error loading embeddings: {str(e)}")
            self.embeddings = {}
    
    def save_embeddings(self):
        """Save embeddings to storage file"""
        try:
            with open(self.storage_path, 'w') as f:
                json.dump(self.embeddings, f, indent=2)
            logger.info(f"Saved {len(self.embeddings)} embeddings to {self.storage_path}")
            return True
        except Exception as e:
            logger.error(f"Error saving embeddings: {str(e)}")
            return False
    
    def save_embedding(self, person_id, name, user_type, embedding):
        """
        Save a new face embedding
        
        Args:
            person_id: Unique identifier for the person
            name: Name of the person
            user_type: Type of user (student/faculty)
            embedding: Face embedding to save
            
        Returns:
            bool: True if successful, False otherwise
        """
        try:
            # Convert numpy array to list for JSON serialization
            embedding_list = embedding.tolist() if hasattr(embedding, 'tolist') else list(embedding)
            
            # Save embedding
            self.embeddings[person_id] = {
                "name": name,
                "user_type": user_type,
                "embedding": embedding_list,
                "created_at": datetime.now().isoformat(),
                "updated_at": datetime.now().isoformat()
            }
            
            # Save to file
            success = self.save_embeddings()
            
            if success:
                logger.info(f"Saved embedding for {name} ({person_id})")
            else:
                logger.error(f"Failed to save embedding for {name} ({person_id})")
                
            return success
            
        except Exception as e:
            logger.error(f"Error saving embedding for {person_id}: {str(e)}")
            return False
    
    def find_match(self, embedding, threshold=0.45):
        """
        Find the best match for a given embedding
        
        Args:
            embedding: Face embedding to match
            threshold: Minimum similarity threshold
            
        Returns:
            tuple: (person_id, name, confidence) or (None, None, 0) if no match
        """
        try:
            best_match_id = None
            best_match_name = None
            best_confidence = 0.0
            
            # Convert input embedding to numpy array
            query_embedding = np.array(embedding)
            
            # Compare with all stored embeddings
            for person_id, data in self.embeddings.items():
                stored_embedding = np.array(data["embedding"])
                
                # Calculate cosine similarity
                dot_product = np.dot(query_embedding, stored_embedding)
                norm_query = np.linalg.norm(query_embedding)
                norm_stored = np.linalg.norm(stored_embedding)
                
                if norm_query == 0 or norm_stored == 0:
                    continue
                    
                similarity = dot_product / (norm_query * norm_stored)
                
                if similarity > best_confidence:
                    best_confidence = similarity
                    best_match_id = person_id
                    best_match_name = data["name"]
            
            # Check if best match meets threshold
            if best_confidence >= threshold:
                logger.info(f"Found match: {best_match_name} ({best_match_id}) with confidence {best_confidence:.4f}")
                return best_match_id, best_match_name, best_confidence
            else:
                logger.info(f"No match found above threshold. Best confidence: {best_confidence:.4f}")
                return None, None, best_confidence
                
        except Exception as e:
            logger.error(f"Error finding match: {str(e)}")
            return None, None, 0.0
    
    def verify_face(self, target_person_id, embedding, threshold=0.45):
        """
        Verify if a face matches a specific person
        
        Args:
            target_person_id: ID of the person to verify against
            embedding: Face embedding to verify
            threshold: Minimum similarity threshold
            
        Returns:
            tuple: (is_match, confidence)
        """
        try:
            if target_person_id not in self.embeddings:
                logger.warning(f"Person ID {target_person_id} not found in database")
                return False, 0.0
            
            # Get stored embedding
            stored_data = self.embeddings[target_person_id]
            stored_embedding = np.array(stored_data["embedding"])
            
            # Convert input embedding to numpy array
            query_embedding = np.array(embedding)
            
            # Calculate cosine similarity
            dot_product = np.dot(query_embedding, stored_embedding)
            norm_query = np.linalg.norm(query_embedding)
            norm_stored = np.linalg.norm(stored_embedding)
            
            if norm_query == 0 or norm_stored == 0:
                return False, 0.0
                
            similarity = dot_product / (norm_query * norm_stored)
            
            is_match = similarity >= threshold
            logger.info(f"Verification for {target_person_id}: {is_match} (confidence: {similarity:.4f})")
            
            return is_match, similarity
            
        except Exception as e:
            logger.error(f"Error verifying face: {str(e)}")
            return False, 0.0
    
    def list_all_faces(self):
        """
        List all registered faces
        
        Returns:
            list: Information about all registered faces
        """
        try:
            faces = []
            for person_id, data in self.embeddings.items():
                faces.append({
                    "person_id": person_id,
                    "name": data["name"],
                    "user_type": data["user_type"],
                    "created_at": data["created_at"],
                    "updated_at": data["updated_at"]
                })
            
            return faces
            
        except Exception as e:
            logger.error(f"Error listing faces: {str(e)}")
            return []