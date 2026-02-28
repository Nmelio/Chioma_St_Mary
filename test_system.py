#!/usr/bin/env python3
"""
Test script for the Age Group Recognition System
"""

import requests
import base64
import json
import os
from PIL import Image
import io
import numpy as np

class SystemTester:
    def __init__(self, base_url="http://localhost:5000"):
        self.base_url = base_url
        self.test_results = []
    
    def test_health_endpoint(self):
        """Test the health check endpoint"""
        try:
            response = requests.get(f"{self.base_url}/health")
            result = {
                "test": "Health Check",
                "status": "PASS" if response.status_code == 200 else "FAIL",
                "response": response.json() if response.status_code == 200 else response.text,
                "status_code": response.status_code
            }
        except Exception as e:
            result = {
                "test": "Health Check",
                "status": "FAIL",
                "error": str(e)
            }
        
        self.test_results.append(result)
        return result
    
    def create_test_image(self, width=224, height=224):
        """Create a simple test image"""
        # Create a random image
        img_array = np.random.randint(0, 255, (height, width, 3), dtype=np.uint8)
        img = Image.fromarray(img_array)
        
        # Convert to base64
        buffer = io.BytesIO()
        img.save(buffer, format='JPEG')
        img_str = base64.b64encode(buffer.getvalue()).decode()
        
        return f"data:image/jpeg;base64,{img_str}"
    
    def test_predict_endpoint(self):
        """Test the prediction endpoint"""
        try:
            test_image = self.create_test_image()
            payload = {"image": test_image}
            
            response = requests.post(
                f"{self.base_url}/predict",
                json=payload,
                headers={"Content-Type": "application/json"}
            )
            
            result = {
                "test": "Predict Endpoint",
                "status": "PASS" if response.status_code == 200 else "FAIL",
                "response": response.json() if response.status_code == 200 else response.text,
                "status_code": response.status_code
            }
        except Exception as e:
            result = {
                "test": "Predict Endpoint",
                "status": "FAIL",
                "error": str(e)
            }
        
        self.test_results.append(result)
        return result
    
    def test_upload_endpoint(self):
        """Test the file upload endpoint"""
        try:
            # Create a test image file
            test_image = self.create_test_image()
            
            # Convert base64 to image file
            img_data = base64.b64decode(test_image.split(',')[1])
            files = {'file': ('test.jpg', img_data, 'image/jpeg')}
            
            response = requests.post(
                f"{self.base_url}/upload",
                files=files
            )
            
            result = {
                "test": "Upload Endpoint",
                "status": "PASS" if response.status_code == 200 else "FAIL",
                "response": response.json() if response.status_code == 200 else response.text,
                "status_code": response.status_code
            }
        except Exception as e:
            result = {
                "test": "Upload Endpoint",
                "status": "FAIL",
                "error": str(e)
            }
        
        self.test_results.append(result)
        return result
    
    def test_invalid_image(self):
        """Test with invalid image data"""
        try:
            payload = {"image": "invalid_image_data"}
            
            response = requests.post(
                f"{self.base_url}/predict",
                json=payload,
                headers={"Content-Type": "application/json"}
            )
            
            # Should return an error
            result = {
                "test": "Invalid Image Test",
                "status": "PASS" if response.status_code != 200 else "FAIL",
                "response": response.json() if response.status_code == 200 else response.text,
                "status_code": response.status_code,
                "note": "Should return error for invalid image"
            }
        except Exception as e:
            result = {
                "test": "Invalid Image Test",
                "status": "FAIL",
                "error": str(e)
            }
        
        self.test_results.append(result)
        return result
    
    def run_all_tests(self):
        """Run all system tests"""
        print("🧪 Running Age Group Recognition System Tests")
        print("=" * 50)
        
        tests = [
            self.test_health_endpoint,
            self.test_predict_endpoint,
            self.test_upload_endpoint,
            self.test_invalid_image
        ]
        
        for test_func in tests:
            print(f"\n🔍 Running {test_func.__name__}...")
            result = test_func()
            status_icon = "✅" if result["status"] == "PASS" else "❌"
            print(f"{status_icon} {result['test']}: {result['status']}")
            
            if "error" in result:
                print(f"   Error: {result['error']}")
            elif "status_code" in result:
                print(f"   Status Code: {result['status_code']}")
        
        self.print_summary()
    
    def print_summary(self):
        """Print test summary"""
        print("\n" + "=" * 50)
        print("📊 TEST SUMMARY")
        print("=" * 50)
        
        passed = sum(1 for result in self.test_results if result["status"] == "PASS")
        total = len(self.test_results)
        
        print(f"Total Tests: {total}")
        print(f"Passed: {passed}")
        print(f"Failed: {total - passed}")
        print(f"Success Rate: {(passed/total)*100:.1f}%")
        
        if passed == total:
            print("\n🎉 All tests passed! System is ready to use.")
        else:
            print("\n⚠️  Some tests failed. Please check the system.")
        
        # Detailed results
        print("\n📋 DETAILED RESULTS:")
        for result in self.test_results:
            status_icon = "✅" if result["status"] == "PASS" else "❌"
            print(f"{status_icon} {result['test']}: {result['status']}")

def check_dependencies():
    """Check if all required dependencies are installed"""
    print("🔍 Checking dependencies...")
    
    required_packages = [
        'flask', 'tensorflow', 'opencv-python', 'numpy', 
        'pillow', 'requests', 'scikit-learn'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package.replace('-', '_'))
            print(f"✅ {package}")
        except ImportError:
            print(f"❌ {package} - MISSING")
            missing_packages.append(package)
    
    if missing_packages:
        print(f"\n⚠️  Missing packages: {', '.join(missing_packages)}")
        print("Install with: pip install -r requirements.txt")
        return False
    
    print("\n✅ All dependencies are installed!")
    return True

def main():
    """Main test function"""
    print("🚀 Age Group Recognition System - Test Suite")
    print("=" * 60)
    
    # Check dependencies first
    if not check_dependencies():
        return
    
    # Check if server is running
    print("\n🌐 Checking if server is running...")
    try:
        response = requests.get("http://localhost:5000/health", timeout=5)
        print("✅ Server is running!")
    except requests.exceptions.RequestException:
        print("❌ Server is not running!")
        print("Please start the server with: python app.py")
        return
    
    # Run tests
    tester = SystemTester()
    tester.run_all_tests()

if __name__ == "__main__":
    main()
