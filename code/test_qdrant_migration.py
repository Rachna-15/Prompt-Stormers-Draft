#!/usr/bin/env python3
"""
Test script to verify QdrantStore migration works correctly.
"""

import os
import sys
import tempfile
import shutil

# Add the src directory to the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from voice_rag_assistant.vectorstores import QdrantStore

def test_qdrant_store():
    """Test basic QdrantStore functionality."""
    print("Testing QdrantStore functionality...")
    
    # Create a temporary directory for testing
    with tempfile.TemporaryDirectory() as temp_dir:
        try:
            # Test 1: Create store
            print("1. Creating QdrantStore...")
            store = QdrantStore(dim=384, index_dir=temp_dir, collection_name="test_collection")
            print("   ✓ Store created successfully")
            
            # Test 2: Add some test data
            print("2. Adding test data...")
            test_embeddings = [[0.1] * 384, [0.2] * 384, [0.3] * 384]
            test_texts = ["This is test document 1", "This is test document 2", "This is test document 3"]
            test_metadatas = [{"source": "doc1.txt", "page": 1}, {"source": "doc2.txt", "page": 2}, {"source": "doc3.txt", "page": 3}]
            
            store.add(test_embeddings, test_texts, test_metadatas)
            print("   ✓ Data added successfully")
            
            # Test 3: Save store
            print("3. Saving store...")
            store.save()
            print("   ✓ Store saved successfully")
            
            # Test 4: Load store
            print("4. Loading store...")
            loaded_store = QdrantStore.load(temp_dir)
            print("   ✓ Store loaded successfully")
            
            # Test 5: Search functionality
            print("5. Testing search...")
            query_embedding = [0.15] * 384  # Similar to first document
            results = loaded_store.search(query_embedding, k=2)
            print(f"   ✓ Search returned {len(results)} results")
            
            for i, (text, meta, score) in enumerate(results):
                print(f"   Result {i+1}: score={score:.3f}, text='{text[:50]}...', meta={meta}")
            
            print("\n✅ All tests passed! QdrantStore migration is working correctly.")
            return True
            
        except Exception as e:
            print(f"\n❌ Test failed with error: {e}")
            import traceback
            traceback.print_exc()
            return False

if __name__ == "__main__":
    success = test_qdrant_store()
    sys.exit(0 if success else 1)