import cv2
import numpy as np
from scipy.spatial import distance as dist
import mediapipe as mp
import logging

logger = logging.getLogger(__name__)

class BlinkDetection:
    def __init__(self):
        """Initialize blink detection model"""
        try:
            self.mp_face_mesh = mp.solutions.face_mesh
            self.face_mesh = self.mp_face_mesh.FaceMesh(refine_landmarks=True)
            
            # Eye landmarks
            self.LEFT_EYE = [33, 160, 158, 133, 153, 144]
            self.RIGHT_EYE = [362, 385, 387, 263, 373, 380]
            
            self.EAR_THRESHOLD = 0.20  # Eye Aspect Ratio threshold
            logger.info("Blink detection model initialized successfully")
        except Exception as e:
            logger.error(f"Error initializing blink detection model: {str(e)}")
            raise e
    
    def eye_aspect_ratio(self, eye):
        """
        Calculate eye aspect ratio
        
        Args:
            eye: List of eye landmark coordinates
            
        Returns:
            float: Eye aspect ratio
        """
        try:
            # Compute the euclidean distances between the two sets of
            # vertical eye landmarks (x, y)-coordinates
            A = dist.euclidean(eye[1], eye[5])
            B = dist.euclidean(eye[2], eye[4])
            
            # Compute the euclidean distance between the horizontal
            # eye landmark (x, y)-coordinates
            C = dist.euclidean(eye[0], eye[3])
            
            # Compute the eye aspect ratio
            ear = (A + B) / (2.0 * C)
            return ear
        except Exception as e:
            logger.error(f"Error calculating eye aspect ratio: {str(e)}")
            return 0.0
    
    def detect_blink(self, image):
        """
        Detect blink in an image
        
        Args:
            image: numpy array of the image (RGB format)
            
        Returns:
            bool: True if blink is detected, False otherwise
        """
        try:
            # Process the image with mediapipe face mesh
            results = self.face_mesh.process(image)
            
            if not results.multi_face_landmarks:
                logger.warning("No face landmarks detected for blink detection")
                return False
            
            # Get image dimensions
            h, w = image.shape[:2]
            
            # Check each detected face
            for face_landmarks in results.multi_face_landmarks:
                # Extract left and right eye coordinates
                left_eye = []
                right_eye = []
                
                for idx in self.LEFT_EYE:
                    landmark = face_landmarks.landmark[idx]
                    x = int(landmark.x * w)
                    y = int(landmark.y * h)
                    left_eye.append((x, y))
                
                for idx in self.RIGHT_EYE:
                    landmark = face_landmarks.landmark[idx]
                    x = int(landmark.x * w)
                    y = int(landmark.y * h)
                    right_eye.append((x, y))
                
                # Calculate eye aspect ratio for both eyes
                ear_left = self.eye_aspect_ratio(left_eye)
                ear_right = self.eye_aspect_ratio(right_eye)
                
                # Average the eye aspect ratio together for both eyes
                ear_avg = (ear_left + ear_right) / 2.0
                
                # Check if blink is detected (EAR below threshold)
                if ear_avg < self.EAR_THRESHOLD:
                    logger.info("Blink detected - liveness confirmed")
                    return True
            
            logger.info("No blink detected - liveness check failed")
            return False
            
        except Exception as e:
            logger.error(f"Error detecting blink: {str(e)}")
            return False