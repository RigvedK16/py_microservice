import requests
import base64
import json
import os

BASE_URL = "http://localhost:5000"

def simple_test():
    print("🧪 Simple Test with Single Image")
    
    # Test health first
    response = requests.get(f'{BASE_URL}/health')
    print("Health:", response.json())
    
    # Test with your specific image
    image_path = "test_images/img1.jpeg"
    
    if not os.path.exists(image_path):
        print(f"❌ Image not found: {image_path}")
        print("Current directory:", os.getcwd())
        print("Files in test_images:", os.listdir('test_images') if os.path.exists('test_images') else "No test_images folder")
        return
    
    # Register the face
    with open(image_path, 'rb') as f:
        image_data = base64.b64encode(f.read()).decode('utf-8')
    
    data = {
        'image': image_data,
        'person_id': '001',
        'name': 'Test User',
        'user_type': 'student'
    }
    
    print("Registering face...")
    response = requests.post(f'{BASE_URL}/register', json=data)
    result = response.json()
    print("Registration result:", result)
    
    # List all faces
    print("\nListing faces...")
    response = requests.get(f'{BASE_URL}/list')
    print("Faces list:", response.json())

if __name__ == "__main__":
    simple_test()