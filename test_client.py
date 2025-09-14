import requests
import base64
import json
import time
import os

BASE_URL = "http://localhost:5000"

def test_health():
    """Test health endpoint"""
    try:
        response = requests.get(f'{BASE_URL}/health')
        print("🩺 Health Check:")
        print(json.dumps(response.json(), indent=2))
        return response.status_code == 200
    except Exception as e:
        print(f"❌ Health check failed: {e}")
        return False

def test_list_faces():
    """List all registered faces"""
    try:
        response = requests.get(f'{BASE_URL}/list')
        print("\n👥 Registered Faces:")
        data = response.json()
        print(json.dumps(data, indent=2))
        return data['success']
    except Exception as e:
        print(f"❌ List faces failed: {e}")
        return False

def test_register_face(image_path, person_id, name, user_type='student'):
    """Register a new face"""
    try:
        with open(image_path, 'rb') as f:
            image_data = base64.b64encode(f.read()).decode('utf-8')
        
        data = {
            'image': image_data,
            'person_id': person_id,
            'name': name,
            'user_type': user_type
        }
        
        print(f"\n📝 Registering {name} ({person_id})...")
        response = requests.post(f'{BASE_URL}/register', json=data)
        result = response.json()
        print(json.dumps(result, indent=2))
        return result['success']
    except Exception as e:
        print(f"❌ Registration failed: {e}")
        return False

def test_recognize_face(image_path, subject='Math', class_name='10th', division='A'):
    """Recognize faces in an image"""
    try:
        with open(image_path, 'rb') as f:
            image_data = base64.b64encode(f.read()).decode('utf-8')
        
        data = {
            'image': image_data,
            'subject': subject,
            'class': class_name,
            'division': division
        }
        
        print(f"\n🔍 Recognizing faces in {image_path}...")
        response = requests.post(f'{BASE_URL}/recognize', json=data)
        result = response.json()
        print(json.dumps(result, indent=2))
        return result['success']
    except Exception as e:
        print(f"❌ Recognition failed: {e}")
        return False

def test_verify_face(image_path, person_id):
    """Verify if face matches specific person"""
    try:
        with open(image_path, 'rb') as f:
            image_data = base64.b64encode(f.read()).decode('utf-8')
        
        data = {
            'image': image_data,
            'person_id': person_id
        }
        
        print(f"\n✅ Verifying against person ID {person_id}...")
        response = requests.post(f'{BASE_URL}/verify', json=data)
        result = response.json()
        print(json.dumps(result, indent=2))
        return result['success']
    except Exception as e:
        print(f"❌ Verification failed: {e}")
        return False

def run_comprehensive_test():
    """Run all tests in sequence"""
    print("🚀 Starting Comprehensive Test Suite")
    print("=" * 50)
    
    # Test 1: Health check
    if not test_health():
        print("❌ Cannot proceed - service not healthy")
        return False
    
    # Test 2: List current faces (should be empty initially)
    test_list_faces()
    
    # Test 3: Register first person
    if os.path.exists('img1.jpeg'):
        registered1 = test_register_face('img1.jpeg', '001', 'John Doe')
        
        # Test 4: Register second person
        if os.path.exists('img2.jpeg'):
            registered2 = test_register_face('img2.jpeg', '002', 'Jane Smith')
            
            # Test 5: List faces after registration
            test_list_faces()
            
            # Test 6: Recognize the registered faces
            if registered1:
                test_recognize_face('img1.jpeg')
            
            if registered2:
                test_recognize_face('img2.jpeg')
            
            # Test 7: Verify specific person
            if registered1:
                test_verify_face('img1.jpeg', '001')
            
            # Test 8: Test with group image (if available)
            if os.path.exists('test_images/group.jpg'):
                test_recognize_face('test_images/group.jpg')
    
    print("\n" + "=" * 50)
    print("🎉 Test Suite Completed!")
    return True

if __name__ == "__main__":
    run_comprehensive_test()