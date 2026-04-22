"""
Script to update timestamps for existing images in the database
Sets all images to current date/time
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

from datetime import datetime
import chromadb

def update_all_timestamps():
    """Update timestamps for all images to current time"""
    
    print("🔄 Updating timestamps for existing images...")
    
    # Initialize database directly
    client = chromadb.PersistentClient(path="data/chromadb")
    collection = client.get_or_create_collection(name="image_rag")
    
    # Get all images
    results = collection.get(include=['metadatas', 'documents'])
    
    if not results['ids']:
        print("No images found in database.")
        return
    
    print(f"Found {len(results['ids'])} images")
    
    # Current timestamp
    current_time = datetime.now().isoformat()
    print(f"Setting all timestamps to: {current_time}")
    
    # Update each image
    updated_count = 0
    for i, image_id in enumerate(results['ids']):
        metadata = results['metadatas'][i]
        
        # Update timestamp
        old_timestamp = metadata.get('timestamp', 'None')
        metadata['timestamp'] = current_time
        
        # Update in database
        try:
            collection.update(
                ids=[image_id],
                metadatas=[metadata]
            )
            updated_count += 1
            print(f"  ✅ Updated {image_id[:20]}... (was: {old_timestamp})")
        except Exception as e:
            print(f"  ❌ Failed to update {image_id}: {e}")
    
    print(f"\n✅ Successfully updated {updated_count}/{len(results['ids'])} images!")
    print(f"All images now have timestamp: {current_time}")

if __name__ == "__main__":
    update_all_timestamps()
