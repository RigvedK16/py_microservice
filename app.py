import os
import cv2
import numpy as np
import base64
from datetime import datetime
from flask import Flask, request, jsonify
from flask_cors import CORS
from dotenv import load_dotenv
import logging

# Import custom modules
from face_recognition.face_detection import FaceDetection
from face_recognition.face_recognition import FaceRecognition
from face_recognition.blink_detection import BlinkDetection
from face_recognition.embeddings import EmbeddingManager

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)

# Initialize components
try:
    face_detector = FaceDetection()
    face_recognizer = FaceRecognition()
    blink_detector = BlinkDetection()
    embedding_manager = EmbeddingManager()
    
    logger.info("All face recognition components initialized successfully")
except Exception as e:
    logger.error(f"Error initializing components: {str(e)}")
    raise e

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        "status": "ok", 
        "message": "Face Recognition Microservice is running",
        "timestamp": datetime.now().isoformat()
    })

@app.route('/recognize', methods=['POST'])
def recognize_face():
    """Recognize faces in an image and record attendance"""
    try:
        # Get request data
        data = request.get_json()
        if not data or 'image' not in data:
            return jsonify({
                "success": False, 
                "error": "No image data provided"
            }), 400
        
        image_data = data['image']
        subject = data.get('subject', 'General')
        class_name = data.get('class', 'Default')
        division = data.get('division', 'A')
        
        # Convert base64 to image
        try:
            nparr = np.frombuffer(base64.b64decode(image_data), np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            if img is None:
                return jsonify({
                    "success": False, 
                    "error": "Invalid image data"
                }), 400
        except Exception as e:
            return jsonify({
                "success": False, 
                "error": f"Error decoding image: {str(e)}"
            }), 400
        
        # Detect faces
        faces = face_detector.detect_faces(img)
        
        if not faces:
            return jsonify({
                "success": False, 
                "error": "No faces detected in the image"
            }), 400
        
        # Check for blink (liveness detection)
        rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        blink_detected = blink_detector.detect_blink(rgb_img)
        
        if not blink_detected:
            return jsonify({
                "success": False, 
                "error": "Liveness check failed. Please ensure you're a real person."
            }), 400
        
        # Recognize faces
        results = []
        for face in faces:
            embedding = face_recognizer.get_embedding(face)
            
            # Find matching person in database
            person_id, name, confidence = embedding_manager.find_match(embedding)
            
            if person_id and confidence > 0.45:  # Confidence threshold
                # Record attendance
                now = datetime.now()
                
                results.append({
                    "person_id": person_id,
                    "name": name,
                    "roll_no": person_id,  # Assuming person_id is roll number for students
                    "confidence": float(confidence),
                    "timestamp": now.isoformat(),
                    "subject": subject,
                    "class": class_name,
                    "division": division
                })
        
        if results:
            return jsonify({
                "success": True, 
                "results": results,
                "message": f"Recognized {len(results)} person(s)"
            })
        else:
            return jsonify({
                "success": False, 
                "error": "No recognized faces or confidence below threshold"
            }), 400
            
    except Exception as e:
        logger.error(f"Error in recognize_face: {str(e)}")
        return jsonify({
            "success": False, 
            "error": f"Internal server error: {str(e)}"
        }), 500

@app.route('/register', methods=['POST'])
def register_face():
    """Register a new face in the system"""
    try:
        data = request.get_json()
        if not data or 'image' not in data or 'person_id' not in data or 'name' not in data:
            return jsonify({
                "success": False, 
                "error": "Missing required fields: image, person_id, name"
            }), 400
        
        image_data = data['image']
        person_id = data['person_id']
        name = data['name']
        user_type = data.get('user_type', 'student')  # student or faculty
        
        # Convert base64 to image
        try:
            nparr = np.frombuffer(base64.b64decode(image_data), np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            if img is None:
                return jsonify({
                    "success": False, 
                    "error": "Invalid image data"
                }), 400
        except Exception as e:
            return jsonify({
                "success": False, 
                "error": f"Error decoding image: {str(e)}"
            }), 400
        
        # Detect and extract face embedding
        faces = face_detector.detect_faces(img)
        
        if not faces:
            return jsonify({
                "success": False, 
                "error": "No faces detected in the image"
            }), 400
        
        if len(faces) > 1:
            return jsonify({
                "success": False, 
                "error": "Multiple faces detected. Please provide an image with only one face."
            }), 400
        
        # Get face embedding
        embedding = face_recognizer.get_embedding(faces[0])
        
        # Save embedding to database
        success = embedding_manager.save_embedding(person_id, name, user_type, embedding)
        
        if success:
            return jsonify({
                "success": True, 
                "message": f"Face registered successfully for {name} ({person_id})"
            })
        else:
            return jsonify({
                "success": False, 
                "error": "Failed to save face embedding"
            }), 500
        
    except Exception as e:
        logger.error(f"Error in register_face: {str(e)}")
        return jsonify({
            "success": False, 
            "error": f"Internal server error: {str(e)}"
        }), 500

@app.route('/verify', methods=['POST'])
def verify_face():
    """Verify if a face matches a specific person"""
    try:
        data = request.get_json()
        if not data or 'image' not in data or 'person_id' not in data:
            return jsonify({
                "success": False, 
                "error": "Missing required fields: image, person_id"
            }), 400
        
        image_data = data['image']
        target_person_id = data['person_id']
        
        # Convert base64 to image
        try:
            nparr = np.frombuffer(base64.b64decode(image_data), np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            if img is None:
                return jsonify({
                    "success": False, 
                    "error": "Invalid image data"
                }), 400
        except Exception as e:
            return jsonify({
                "success": False, 
                "error": f"Error decoding image: {str(e)}"
            }), 400
        
        # Detect faces
        faces = face_detector.detect_faces(img)
        
        if not faces:
            return jsonify({
                "success": False, 
                "error": "No faces detected in the image"
            }), 400
        
        if len(faces) > 1:
            return jsonify({
                "success": False, 
                "error": "Multiple faces detected. Please provide an image with only one face."
            }), 400
        
        # Get face embedding
        embedding = face_recognizer.get_embedding(faces[0])
        
        # Verify against target person
        is_match, confidence = embedding_manager.verify_face(target_person_id, embedding)
        
        return jsonify({
            "success": True,
            "is_match": is_match,
            "confidence": float(confidence),
            "verified": is_match and confidence > 0.45  # Confidence threshold
        })
        
    except Exception as e:
        logger.error(f"Error in verify_face: {str(e)}")
        return jsonify({
            "success": False, 
            "error": f"Internal server error: {str(e)}"
        }), 500

@app.route('/list', methods=['GET'])
def list_registered_faces():
    """List all registered faces"""
    try:
        faces = embedding_manager.list_all_faces()
        return jsonify({
            "success": True,
            "count": len(faces),
            "faces": faces
        })
    except Exception as e:
        logger.error(f"Error in list_registered_faces: {str(e)}")
        return jsonify({
            "success": False, 
            "error": f"Internal server error: {str(e)}"
        }), 500

if __name__ == '__main__':
    host = os.getenv('HOST', '0.0.0.0')
    port = int(os.getenv('PORT', 5000))
    debug = os.getenv('DEBUG', 'False').lower() == 'true'
    
    logger.info(f"Starting Face Recognition Microservice on {host}:{port}")
    app.run(host=host, port=port, debug=debug)