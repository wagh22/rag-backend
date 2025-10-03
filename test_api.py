#!/usr/bin/env python3
"""
Test script for RAG Backend API
"""

import requests
import json
import time

BASE_URL = "http://localhost:8000"

def test_health():
    """Test the health endpoint"""
    print("Testing health endpoint...")
    try:
        response = requests.get(f"{BASE_URL}/api/v1/health")
        print(f"Health Status: {response.status_code}")
        print(f"Response: {response.json()}")
        return response.status_code == 200
    except Exception as e:
        print(f"Health check failed: {e}")
        return False

def test_upload():
    """Test document upload"""
    print("\nTesting document upload...")
    
    test_doc = {
        "filename": "test_policy.txt",
        "text": "This is a test company policy document. Employees must follow all safety protocols. Vacation requests must be submitted 2 weeks in advance. Remote work is allowed on Fridays.",
        "metadata": {"type": "policy", "department": "HR", "version": "1.0"}
    }
    
    try:
        response = requests.post(f"{BASE_URL}/api/v1/upload", json=test_doc)
        print(f"Upload Status: {response.status_code}")
        print(f"Response: {response.json()}")
        return response.status_code == 200
    except Exception as e:
        print(f"Upload failed: {e}")
        return False

def test_csv_upload():
    """Test CSV upload"""
    print("\nTesting CSV upload...")
    
    csv_content = """name,department,role,salary
John Doe,Engineering,Senior Developer,95000
Jane Smith,Marketing,Marketing Manager,75000
Bob Johnson,Sales,Sales Representative,65000
Alice Brown,HR,HR Specialist,60000"""
    
    csv_doc = {
        "filename": "employees.csv",
        "text": csv_content,
        "metadata": {"type": "employee_data", "source": "HR_system", "year": "2024"}
    }
    
    try:
        response = requests.post(f"{BASE_URL}/api/v1/upload", json=csv_doc)
        print(f"CSV Upload Status: {response.status_code}")
        print(f"Response: {response.json()}")
        return response.status_code == 200
    except Exception as e:
        print(f"CSV upload failed: {e}")
        return False

def test_embed():
    """Test embedding generation"""
    print("\nTesting embedding generation...")
    
    embed_request = {
        "text": "What is the company vacation policy?"
    }
    
    try:
        response = requests.post(f"{BASE_URL}/api/v1/embed", json=embed_request)
        print(f"Embed Status: {response.status_code}")
        if response.status_code == 200:
            result = response.json()
            print(f"Embedding model: {result['model']}")
            print(f"Embedding dimension: {len(result['embedding'])}")
            print(f"First 5 values: {result['embedding'][:5]}")
        else:
            print(f"Response: {response.json()}")
        return response.status_code == 200
    except Exception as e:
        print(f"Embedding failed: {e}")
        return False

def test_search():
    """Test document search"""
    print("\nTesting document search...")
    
    search_request = {
        "query": "vacation policy requirements",
        "top_k": 3
    }
    
    try:
        response = requests.post(f"{BASE_URL}/api/v1/search", json=search_request)
        print(f"Search Status: {response.status_code}")
        if response.status_code == 200:
            result = response.json()
            print(f"Total results: {result['total_results']}")
            for i, res in enumerate(result['results']):
                print(f"\nResult {i+1}:")
                print(f"  Score: {res['score']:.3f}")
                print(f"  Content: {res['content'][:100]}...")
                print(f"  Metadata: {res['metadata']}")
        else:
            print(f"Response: {response.json()}")
        return response.status_code == 200
    except Exception as e:
        print(f"Search failed: {e}")
        return False

def test_filtered_search():
    """Test search with metadata filters"""
    print("\nTesting filtered search...")
    
    search_request = {
        "query": "employee information",
        "top_k": 5,
        "filters": {"type": "employee_data"}
    }
    
    try:
        response = requests.post(f"{BASE_URL}/api/v1/search", json=search_request)
        print(f"Filtered Search Status: {response.status_code}")
        if response.status_code == 200:
            result = response.json()
            print(f"Filtered results: {result['total_results']}")
            for i, res in enumerate(result['results']):
                print(f"\nFiltered Result {i+1}:")
                print(f"  Score: {res['score']:.3f}")
                print(f"  Content: {res['content'][:100]}...")
                print(f"  Type: {res['metadata'].get('type', 'N/A')}")
        else:
            print(f"Response: {response.json()}")
        return response.status_code == 200
    except Exception as e:
        print(f"Filtered search failed: {e}")
        return False

def test_stats():
    """Test document statistics"""
    print("\nTesting document statistics...")
    
    try:
        response = requests.get(f"{BASE_URL}/api/v1/documents/stats")
        print(f"Stats Status: {response.status_code}")
        print(f"Response: {response.json()}")
        return response.status_code == 200
    except Exception as e:
        print(f"Stats failed: {e}")
        return False

def main():
    """Run all tests"""
    print("=" * 50)
    print("RAG Backend API Test Suite")
    print("=" * 50)
    
    # Wait a moment for the server to be ready
    print("Waiting for server to be ready...")
    time.sleep(2)
    
    tests = [
        ("Health Check", test_health),
        ("Document Upload", test_upload),
        ("CSV Upload", test_csv_upload),
        ("Embedding Generation", test_embed),
        ("Document Search", test_search),
        ("Filtered Search", test_filtered_search),
        ("Document Stats", test_stats)
    ]
    
    results = []
    for test_name, test_func in tests:
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"Test '{test_name}' crashed: {e}")
            results.append((test_name, False))
    
    # Summary
    print("\n" + "=" * 50)
    print("TEST SUMMARY")
    print("=" * 50)
    
    passed = 0
    for test_name, result in results:
        status = "PASS" if result else "FAIL"
        print(f"{test_name}: {status}")
        if result:
            passed += 1
    
    print(f"\nPassed: {passed}/{len(tests)}")
    
    if passed == len(tests):
        print("🎉 All tests passed! The RAG backend is working correctly.")
    else:
        print("❌ Some tests failed. Check the output above for details.")

if __name__ == "__main__":
    main()
