"""
Simple timestamp updater - Run this in Streamlit
Add this temporarily to app.py to update timestamps
"""

# Add this code to the bottom of app.py temporarily, then run it once

import streamlit as st
from datetime import datetime

def update_timestamps_page():
    """One-time timestamp update utility"""
    st.title("🔧 Update Timestamps")
    
    st.warning("This will update all existing images to have the current timestamp")
    
    if st.button("Update All Timestamps"):
        try:
            # Get RAG instance
            from src.rag import MultimodalRAG
            rag = MultimodalRAG()
            
            # Current time
            current_time = datetime.now().isoformat()
            
            # Get all images
            images = rag.db.collection.get(include=['metadatas'])
            
            if not images['ids']:
                st.info("No images found")
                return
            
            st.info(f"Found {len(images['ids'])} images")
            
            # Update each
            updated = 0
            for i, img_id in enumerate(images['ids']):
                metadata = images['metadatas'][i]
                old_time = metadata.get('timestamp', 'None')
                metadata['timestamp'] = current_time
                
                rag.db.collection.update(
                    ids=[img_id],
                    metadatas=[metadata]
                )
                updated += 1
                st.write(f"✅ {img_id[:20]}... (was: {old_time})")
            
            st.success(f"Updated {updated} images to: {current_time}")
            
        except Exception as e:
            st.error(f"Error: {e}")
