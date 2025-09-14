import cv2
import numpy as np
import logging
import os

logger = logging.getLogger(__name__)

class Face:
    """Simple face object to mimic insightface behavior"""
    def __init__(self, bbox, embedding):
        self.bbox = bbox
        self.normed_embedding = embedding

class FaceDetection:
    def __init__(self):
        """Initialize face detection using OpenCV"""
        try:
            # Use OpenCV's built-in face detection
            self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
            
            if self.face_cascade.empty():
                raise Exception("Could not load face cascade classifier")
            
            logger.info("OpenCV face detection initialized successfully")
            
        except Exception as e:
            logger.error(f"Error initializing face detection: {str(e)}")
            raise e
    
    def detect_faces(self, image):
        """
        Detect faces in an image using OpenCV
        
        Args:
            image: Input image (BGR format)
            
        Returns:
            list: List of Face objects
        """
        try:
            # Convert to grayscale for detection
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            
            # Detect faces
            faces = self.face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(30, 30)
            )
            
            face_objects = []
            
            for (x, y, w, h) in faces:
                # Extract face region
                face_region = image[y:y+h, x:x+w]
                
                # Generate a simple embedding (you can replace this with a proper face recognition model)
                embedding = self.generate_simple_embedding(face_region)
                
                # Create face object
                face_obj = Face(bbox=(x, y, w, h), embedding=embedding)
                face_objects.append(face_obj)
            
            logger.info(f"Detected {len(face_objects)} faces")
            return face_objects
            
        except Exception as e:
            logger.error(f"Error detecting faces: {str(e)}")
            return []
    
    def generate_simple_embedding(self, face_region):
        """
        Generate a simple embedding from face region
        This is a placeholder - in production, you'd use a proper face recognition model
        """
        try:
            # Resize face to standard size
            resized_face = cv2.resize(face_region, (128, 128))
            
            # Convert to grayscale and flatten
            gray_face = cv2.cvtColor(resized_face, cv2.COLOR_BGR2GRAY)
            
            # Simple histogram-based feature extraction
            hist = cv2.calcHist([gray_face], [0], None, [256], [0, 256])
            
            # Normalize and create embedding
            embedding = hist.flatten()
            embedding = embedding / np.linalg.norm(embedding)  # L2 normalize
            
            # Pad or truncate to fixed size (512 dimensions)
            if len(embedding) < 512:
                embedding = np.pad(embedding, (0, 512 - len(embedding)))
            else:
                embedding = embedding[:512]
            
            return embedding.astype(np.float32)
            
        except Exception as e:
            logger.error(f"Error generating embedding: {str(e)}")
            return np.random.random(512).astype(np.float32)  # Fallback random embedding