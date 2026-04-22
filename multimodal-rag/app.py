"""
Streamlit Application - Multimodal RAG System
Web interface for image upload, search, and chatbot interaction
"""

import streamlit as st
import sys
from pathlib import Path
from PIL import Image
import io
import json
from datetime import datetime

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.rag import MultimodalRAG
import config

# Page configuration
st.set_page_config(
    page_title="I-Search",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #555;
        margin-bottom: 0.5rem;
    }
    .info-box {
        padding: 1rem;
        border-radius: 0.5rem;
        background-color: #f0f2f6;
        margin: 1rem 0;
    }
    .success-box {
        padding: 1rem;
        border-radius: 0.5rem;
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
    }
    .error-box {
        padding: 1rem;
        border-radius: 0.5rem;
        background-color: #f8d7da;
        border: 1px solid #f5c6cb;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def initialize_rag():
    """Initialize RAG system (cached)"""
    
    # Validate configuration
    is_valid, errors = config.validate_config()
    
    if not is_valid:
        st.error("Configuration Error:")
        for error in errors:
            st.error(f"- {error}")
        st.stop()
    
    try:
        rag = MultimodalRAG(
            groq_api_key=config.GROQ_API_KEY,
            db_path=config.CHROMA_DB_PATH,
            groq_vision_model=config.GROQ_VISION_MODEL,
            groq_chat_model=config.GROQ_CHAT_MODEL,
            embedding_model=config.EMBEDDING_MODEL,
            max_context_tokens=config.MAX_CONTEXT_TOKENS
        )
        return rag
    except Exception as e:
        st.error(f"Failed to initialize RAG system: {e}")
        st.stop()


def main():
    """Main application"""
    
    # Initialize RAG system
    rag = initialize_rag()
    
    # Sidebar
    with st.sidebar:
        st.markdown('<div class="main-header">🔍 I-Search</div>', unsafe_allow_html=True)
        st.markdown("---")
        
        # Navigation
        page = st.radio(
            "Navigation",
            ["📤 Upload Image", "🔎 Semantic Search", "💬 Chatbot", "📊 Database", "🗂️ Albums"],
            label_visibility="collapsed"
        )
        
        st.markdown("---")
        
        # System stats
        stats = rag.get_stats()
        st.markdown("### System Stats")
        st.metric("Total Images", stats['total_images'])
        st.metric("Embedding Dimension", config.EMBEDDING_DIMENSION)
        st.metric("Max Context Tokens", config.MAX_CONTEXT_TOKENS)
        
        st.markdown("---")
        st.markdown("### About")
        st.info("""
        **3-Layer Compression RAG**
        
        - 🔤 OCR Text Extraction
        - 👁️ Vision Description
        - 📝 Dual Summarization
        - 🎯 Intent-Based Retrieval
        - 💡 Token-Efficient Context
        - 🗂️ KNN Auto-Categorization
        """)
    
    # Main content
    if page == "📤 Upload Image":
        upload_page(rag)
    elif page == "🔎 Semantic Search":
        search_page(rag)
    elif page == "💬 Chatbot":
        chatbot_page(rag)
    elif page == "📊 Database":
        database_page(rag)
    elif page == "🗂️ Albums":
        albums_page(rag)


def upload_page(rag):
    """Image upload and processing page"""
    
    st.markdown('<div class="sub-header">Upload and Process Images</div>', unsafe_allow_html=True)
    
    # File uploader
    uploaded_file = st.file_uploader(
        "Choose an image...",
        type=['png', 'jpg', 'jpeg', 'webp', 'bmp'],
        help="Upload an image to process and add to the database"
    )
    
    if uploaded_file is not None:
        # Display image
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.markdown("#### Uploaded Image")
            image = Image.open(uploaded_file)
            st.image(image, use_container_width=True)
        
        with col2:
            st.markdown("#### Image Info")
            st.write(f"**Filename:** {uploaded_file.name}")
            st.write(f"**Size:** {image.size}")
            st.write(f"**Format:** {image.format}")
        
        # Process button
        if st.button("🚀 Process Image", type="primary", use_container_width=True):
            
            # Create permanent storage directory
            images_dir = Path(config.DATA_DIR) / "uploaded_images"
            images_dir.mkdir(parents=True, exist_ok=True)
            
            # Generate unique filename
            import uuid
            from datetime import datetime
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            file_ext = Path(uploaded_file.name).suffix
            unique_filename = f"{timestamp}_{uuid.uuid4().hex[:8]}{file_ext}"
            permanent_path = images_dir / unique_filename
            
            # Save permanently
            with open(permanent_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            
            # Process with progress
            with st.spinner("Processing image..."):
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                status_text.text("Step 1/5: Running OCR...")
                progress_bar.progress(20)
                
                result = rag.process_image(str(permanent_path))
                
                progress_bar.progress(100)
                status_text.text("Processing complete!")
            
            # Display results
            if result['success']:
                # Run KNN on new image and persist category immediately
                try:
                    from src.categorizer import ImageCategorizer
                    categorizer = ImageCategorizer(rag.embedder, k=3)
                    category = categorizer.categorize_new_image(result, db=rag.db)
                    # Clear albums cache so new image appears in Albums
                    if "albums_cache" in st.session_state:
                        del st.session_state["albums_cache"]
                except Exception as cat_err:
                    category = "🖼️ Other"

                st.markdown('<div class="success-box">✅ Image processed successfully!</div>', unsafe_allow_html=True)
                st.markdown(f"**Image ID:** `{result['image_id']}`")
                st.markdown(f"**Category:** {category}")
                st.markdown(f"**Stored at:** `{permanent_path}`")

                # Show warnings if any (e.g., OCR timeout)
                if result.get('warnings'):
                    for warning in result['warnings']:
                        st.warning(f"⚠️ {warning}")
                
                # Tabs for results
                tab1, tab2, tab3, tab4 = st.tabs([
                    "📄 OCR Text",
                    "👁️ Vision Description",
                    "📊 Structured Summary",
                    "💾 Compressed Summary"
                ])
                
                with tab1:
                    st.markdown("#### Extracted Text (OCR)")
                    if result['ocr_text']:
                        st.text_area(
                            "OCR Output",
                            result['ocr_text'],
                            height=200,
                            label_visibility="collapsed"
                        )
                        st.caption(f"Confidence: {result['ocr_confidence']:.2f}%")
                        if 'total_words' in result:
                            st.caption(f"Total unique words: {result['total_words']}")
                    else:
                        if result.get('warnings'):
                            st.info("⏱️ OCR skipped due to timeout (took > 30 seconds)")
                        else:
                            st.info("No text detected in image")
                
                with tab2:
                    st.markdown("#### Image Description")
                    st.write(result['image_description'])
                
                with tab3:
                    st.markdown("#### Structured Summary")
                    st.json(result['structured_summary'])
                
                with tab4:
                    st.markdown("#### Compressed Summary")
                    st.write(result['compressed_summary'])
                    st.caption(f"Token count: {result['compressed_token_count']}")
                
            else:
                st.markdown('<div class="error-box">❌ Processing failed</div>', unsafe_allow_html=True)
                for error in result['errors']:
                    st.error(error)
                # Show warnings even on failure
                if result.get('warnings'):
                    for warning in result['warnings']:
                        st.warning(f"⚠️ {warning}")
                # Clean up on failure
                if permanent_path.exists():
                    permanent_path.unlink()


def distance_to_similarity(distance: float) -> float:
    """Convert ChromaDB L2 distance to similarity percentage (0-100)"""
    # L2 distance: 0 = identical, higher = less similar
    # Use exponential decay: similarity = e^(-distance) * 100
    import math
    similarity = math.exp(-distance) * 100
    return round(similarity, 1)


def search_page(rag):
    """Semantic search page with confidence threshold filter"""
    
    st.markdown('<div class="sub-header">🔎 Semantic Image Search</div>', unsafe_allow_html=True)
    
    # ── Search controls ──────────────────────────────────────────────────────
    search_query = st.text_input(
        "Search query",
        placeholder="e.g., 'office meeting', 'cats', 'charts and graphs'",
        help="Enter a description of what you're looking for"
    )
    
    col1, col2, col3 = st.columns([2, 2, 1])
    with col1:
        # Confidence slider: 0% = show everything, 100% = only exact matches
        confidence_threshold = st.slider(
            "🎯 Minimum Confidence",
            min_value=0,
            max_value=100,
            value=30,
            step=5,
            help="Filter results: only show images whose similarity score is above this threshold. Higher = stricter match.",
            format="%d%%"
        )
    with col2:
        top_k = st.number_input(
            "Max Results to Retrieve",
            min_value=5,
            max_value=50,
            value=27,
            help="How many images to retrieval before applying confidence filter"
        )
    with col3:
        st.markdown("<br>", unsafe_allow_html=True)  # spacing
    
    # Confidence indicator
    if confidence_threshold < 20:
        st.info("🟢 **Low threshold** — showing most images")
    elif confidence_threshold < 50:
        st.info("🟡 **Medium threshold** — balanced filtering")
    elif confidence_threshold < 75:
        st.warning("🟠 **High threshold** — only close matches")
    else:
        st.error("🔴 **Very strict** — only near-identical matches")
    
    if st.button("🔍 Search", type="primary", use_container_width=True):
        if not search_query:
            st.warning("Please enter a search query")
            return
        
        with st.spinner("Searching..."):
            search_result = rag.search_images(search_query, top_k=int(top_k))
        
        if not search_result['success'] or not search_result['results']:
            st.warning("No results found")
            return
        
        # Convert distances → similarity scores and filter
        all_results = search_result['results']
        for r in all_results:
            r['similarity'] = distance_to_similarity(r['distance'])
        
        # Apply confidence threshold
        filtered = [r for r in all_results if r['similarity'] >= confidence_threshold]
        
        # Stats bar
        st.markdown(f"""
        **Retrieved:** {len(all_results)} images  ·  
        **Above {confidence_threshold}% confidence:** {len(filtered)} images  ·  
        **Filtered out:** {len(all_results) - len(filtered)} images
        """)
        
        if not filtered:
            st.warning(f"No images meet the {confidence_threshold}% confidence threshold. Try lowering the slider.")
            # Show the top 3 anyway as hint
            st.markdown("**Closest matches (below threshold):**")
            filtered = all_results[:3]
        
        # ── Gallery grid (3 per row) ──────────────────────────────────────────
        st.markdown("---")
        num_cols = 3
        
        for row_idx in range(0, len(filtered), num_cols):
            cols = st.columns(num_cols)
            
            for col_idx in range(num_cols):
                res_idx = row_idx + col_idx
                if res_idx >= len(filtered):
                    break
                
                result = filtered[res_idx]
                similarity = result['similarity']
                
                # Colour-code confidence badge
                if similarity >= 75:
                    badge = f"🟢 {similarity:.0f}%"
                elif similarity >= 50:
                    badge = f"🟡 {similarity:.0f}%"
                elif similarity >= 25:
                    badge = f"🟠 {similarity:.0f}%"
                else:
                    badge = f"🔴 {similarity:.0f}%"
                
                with cols[col_idx]:
                    # Image thumbnail
                    image_path = result['metadata'].get('image_path', '')
                    if Path(image_path).exists():
                        try:
                            img = Image.open(image_path)
                            st.image(img, use_container_width=True)
                        except:
                            st.info("Preview unavailable")
                    else:
                        st.info("📄 File not found")
                    
                    # Similarity badge + short ID
                    short_id = result['image_id'][:15] + "..." if len(result['image_id']) > 15 else result['image_id']
                    st.markdown(f"**{badge}** · `{short_id}`")
                    
                    # Dropdown for details
                    detail = st.selectbox(
                        "Info",
                        ["Summary", "OCR Text", "Structured Data"],
                        key=f"search_detail_{result['image_id']}_{res_idx}",
                        label_visibility="collapsed"
                    )
                    
                    if detail == "Summary":
                        with st.expander("📝 Summary", expanded=True):
                            st.write(result['compressed_summary'])
                    elif detail == "OCR Text":
                        with st.expander("📄 OCR Text", expanded=True):
                            ocr = result['metadata'].get('raw_ocr_text', '')
                            st.text(ocr if ocr else "No text detected")
                    elif detail == "Structured Data":
                        with st.expander("📊 Structured", expanded=True):
                            try:
                                st.json(json.loads(result['metadata'].get('structured_summary_json', '{}')))
                            except:
                                st.info("Not available")
                    
                    st.markdown("---")




def chatbot_page(rag):
    """Chatbot interface page"""
    
    st.markdown('<div class="sub-header">Image Intelligence Chatbot</div>', unsafe_allow_html=True)
    
    # Initialize chat history
    if 'chat_history' not in st.session_state:
        st.session_state.chat_history = []
    
    # Chat interface
    st.markdown("#### Ask questions about your images")
    st.info("""
    **Example questions:**
    - How many people are in the office images?
    - What text is visible in the latest image?
    - Describe what's happening in image img_abc123
    - Find images with laptops
    """)
    
    # Display chat history
    chat_container = st.container()
    
    with chat_container:
        for message in st.session_state.chat_history:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
                
                # Display images if available
                if "images" in message and message["images"]:
                    st.markdown("---")
                    st.markdown("**📸 Referenced Images:**")
                    
                    # Display images in grid (3 per row)
                    num_images = len(message["images"])
                    num_cols = min(3, num_images)
                    
                    for row_idx in range(0, num_images, num_cols):
                        cols = st.columns(num_cols)
                        
                        for col_idx in range(num_cols):
                            img_idx = row_idx + col_idx
                            if img_idx >= num_images:
                                break
                            
                            img_data = message["images"][img_idx]
                            
                            with cols[col_idx]:
                                # Display image
                                if Path(img_data['path']).exists():
                                    try:
                                        img = Image.open(img_data['path'])
                                        st.image(img, use_container_width=True)
                                    except:
                                        st.info("Image unavailable")
                                
                                # Short ID caption
                                short_id = img_data['id'][:15] + "..." if len(img_data['id']) > 15 else img_data['id']
                                st.caption(f"**{short_id}**")
                                
                                # Expandable description
                                with st.expander("View Description"):
                                    st.write(img_data['description'])
                
                if "metadata" in message:
                    with st.expander("Query Details"):
                        st.json(message["metadata"])
    
    # Chat input
    user_query = st.chat_input("Ask a question about your images...")
    
    if user_query:
        # Add user message
        st.session_state.chat_history.append({
            "role": "user",
            "content": user_query
        })
        
        # Display user message
        with st.chat_message("user"):
            st.markdown(user_query)
        
        # Generate response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                response_data = rag.query(user_query)
            
            if response_data['success']:
                st.markdown(response_data['response'])
                
                # Extract and display images mentioned in the response
                images_to_display = []
                
                # Get all images from database to match IDs
                all_images = rag.list_images()
                
                # Find image IDs in the response
                import re
                response_text = response_data['response']
                image_ids = re.findall(r'img_[a-f0-9]{12}', response_text)
                
                if image_ids:
                    st.markdown("---")
                    st.markdown("**📸 Referenced Images:**")
                    
                    # Get image data for each ID
                    for img_id in image_ids:
                        for img_data in all_images:
                            if img_data['image_id'] == img_id:
                                images_to_display.append({
                                    'id': img_id,
                                    'path': img_data['metadata'].get('image_path', ''),
                                    'description': img_data['compressed_summary']
                                })
                                break
                    
                    # Display images in grid (3 per row)
                    num_images = len(images_to_display)
                    num_cols = min(3, num_images)
                    
                    for row_idx in range(0, num_images, num_cols):
                        cols = st.columns(num_cols)
                        
                        for col_idx in range(num_cols):
                            img_idx = row_idx + col_idx
                            if img_idx >= num_images:
                                break
                            
                            img_info = images_to_display[img_idx]
                            
                            with cols[col_idx]:
                                # Display image
                                if Path(img_info['path']).exists():
                                    try:
                                        img = Image.open(img_info['path'])
                                        st.image(img, use_container_width=True)
                                    except:
                                        st.info("Image unavailable")
                                
                                # Short ID caption
                                short_id = img_info['id'][:15] + "..." if len(img_info['id']) > 15 else img_info['id']
                                st.caption(f"**{short_id}**")
                                
                                # Expandable description
                                with st.expander("View Description"):
                                    st.write(img_info['description'])
                
                # Add metadata
                metadata = {
                    'query_type': response_data['query_type'],
                    'context_tokens': response_data['context_tokens'],
                    'images_retrieved': response_data['images_retrieved']
                }
                
                # Add assistant message with images
                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": response_data['response'],
                    "metadata": metadata,
                    "images": images_to_display if image_ids else []
                })
                
                with st.expander("Query Details"):
                    st.json(metadata)
            else:
                error_msg = f"Error: {response_data['error']}"
                st.error(error_msg)
                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": error_msg
                })
    
    # Clear chat button
    if st.button("🗑️ Clear Chat History"):
        st.session_state.chat_history = []
        st.rerun()


def database_page(rag):
    """Database management page with gallery view"""
    
    st.markdown('<div class="sub-header">Database Management</div>', unsafe_allow_html=True)
    
    # Custom CSS for gallery view
    st.markdown("""
    <style>
        .image-card {
            border: 1px solid #ddd;
            border-radius: 8px;
            padding: 10px;
            margin: 5px;
            background: white;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }
        .image-card:hover {
            box-shadow: 0 4px 8px rgba(0,0,0,0.2);
        }
        .upload-time {
            font-size: 0.8em;
            color: #666;
            font-style: italic;
        }
    </style>
    """, unsafe_allow_html=True)
    
    # Get all images (already sorted by timestamp in database.py)
    images = rag.list_images()
    
    st.markdown(f"### 📸 Total Images: {len(images)}")
    
    if not images:
        st.info("No images in database. Upload some images to get started!")
        return
    
    # Helper function to format timestamp
    def format_timestamp(timestamp_str):
        """Convert ISO timestamp to readable format with relative time"""
        try:
            from datetime import datetime
            dt = datetime.fromisoformat(timestamp_str)
            
            # Relative time
            now = datetime.now()
            diff = now - dt
            
            if diff.days == 0:
                if diff.seconds < 60:
                    relative = "just now"
                elif diff.seconds < 3600:
                    minutes = diff.seconds // 60
                    relative = f"{minutes} min ago"
                else:
                    hours = diff.seconds // 3600
                    relative = f"{hours} hr ago"
            elif diff.days == 1:
                relative = "yesterday"
            elif diff.days < 7:
                relative = f"{diff.days} days ago"
            else:
                relative = dt.strftime("%b %d, %Y")
            
            # Full timestamp
            full = dt.strftime("%Y-%m-%d %I:%M %p")
            
            return relative, full
        except:
            return "Unknown", timestamp_str
    
    # Create gallery grid (3 columns)
    num_cols = 3
    
    # Process images in rows of 3
    for row_idx in range(0, len(images), num_cols):
        cols = st.columns(num_cols)
        
        # Fill each column in this row
        for col_idx in range(num_cols):
            img_idx = row_idx + col_idx
            
            if img_idx >= len(images):
                break
            
            image_data = images[img_idx]
            image_id = image_data['image_id']
            
            with cols[col_idx]:
                # Image card container
                with st.container():
                    # Try to load and display image
                    image_path = image_data['metadata'].get('image_path', '')
                    
                    if Path(image_path).exists():
                        try:
                            img = Image.open(image_path)
                            st.image(img, use_container_width=True)
                        except:
                            st.info("📄 Preview unavailable")
                    else:
                        st.info("📄 File not found")
                    
                    # Image ID (truncated) and timestamp
                    short_id = image_id[:15] + "..." if len(image_id) > 15 else image_id
                    st.caption(f"**ID:** {short_id}")
                    
                    # Upload timestamp
                    timestamp = image_data['metadata'].get('timestamp', '')
                    if timestamp:
                        relative_time, full_time = format_timestamp(timestamp)
                        st.markdown(f'<div class="upload-time">📅 {relative_time}</div>', unsafe_allow_html=True)
                        st.caption(f"🕐 {full_time}")
                    
                    # Dropdown menu for options
                    menu_option = st.selectbox(
                        "View",
                        ["Summary", "OCR Text", "Description", "Structured Data", "Details"],
                        key=f"menu_{image_id}",
                        label_visibility="collapsed"
                    )
                    
                    # Display based on selection
                    if menu_option == "Summary":
                        with st.expander("📝 Compressed Summary", expanded=True):
                            st.write(image_data['compressed_summary'])
                    
                    elif menu_option == "OCR Text":
                        with st.expander("📄 OCR Text", expanded=True):
                            ocr_text = image_data['metadata'].get('raw_ocr_text', 'No OCR text available')
                            if ocr_text:
                                st.text_area(
                                    "OCR",
                                    ocr_text,
                                    height=150,
                                    key=f"ocr_{image_id}",
                                    label_visibility="collapsed"
                                )
                            else:
                                st.info("No text detected")
                    
                    elif menu_option == "Description":
                        with st.expander("👁️ Image Description", expanded=True):
                            desc = image_data['metadata'].get('raw_image_description', 'No description available')
                            st.write(desc)
                    
                    elif menu_option == "Structured Data":
                        with st.expander("📊 Structured Summary", expanded=True):
                            try:
                                structured = json.loads(image_data['metadata']['structured_summary_json'])
                                st.json(structured)
                            except:
                                st.warning("Structured data not available")
                    
                    elif menu_option == "Details":
                        with st.expander("ℹ️ Full Details", expanded=True):
                            st.markdown(f"**Full ID:** `{image_id}`")
                            st.markdown(f"**Path:** `{image_path}`")
                            if timestamp:
                                st.markdown(f"**Uploaded:** {full_time}")
                            
                            # Show all metadata
                            with st.expander("Raw Metadata"):
                                st.json(image_data['metadata'])
                    
                    # Action buttons (inline)
                    col_delete, col_copy = st.columns(2)
                    
                    with col_delete:
                        if st.button("🗑️ Delete", key=f"delete_{image_id}", use_container_width=True):
                            if rag.delete_image(image_id):
                                st.success("Deleted!")
                                st.rerun()
                            else:
                                st.error("Delete failed")
                    
                    with col_copy:
                        if st.button("📋 Copy ID", key=f"copy_{image_id}", use_container_width=True):
                            st.code(image_id, language=None)
                    
                    st.markdown("---")


def albums_page(rag):
    """KNN-based automatic image categorization into Albums"""
    
    K_NEIGHBOURS = 3  # Fixed KNN parameter
    
    st.markdown('<div class="sub-header">🗂️ Image Albums</div>', unsafe_allow_html=True)
    st.caption("Images are automatically grouped into categories using K-Nearest Neighbours (k=3) on their embeddings.")

    # ── Controls ─────────────────────────────────────────────────────────────
    refresh = st.button("🔄 Re-categorize", type="primary",
                        help="Re-run KNN categorization on all images")

    # Clear cache on refresh
    if refresh and "albums_cache" in st.session_state:
        del st.session_state["albums_cache"]

    # ── Run KNN (cached in session_state) ────────────────────────────────────
    if "albums_cache" not in st.session_state:
        with st.spinner("🤖 Categorizing images (new images only — existing categories loaded instantly)…"):
            try:
                from src.categorizer import ImageCategorizer
                images = rag.db.list_all_images()

                if not images:
                    st.info("No images in database yet. Upload some images first.")
                    return

                categorizer = ImageCategorizer(rag.embedder, k=K_NEIGHBOURS)
                # Pass rag.db so newly-classified images are saved persistently
                albums = categorizer.categorize_all(images, db=rag.db, force_reclassify=False)

                st.session_state["albums_cache"] = albums
            except Exception as e:
                st.error(f"Categorization failed: {e}")
                import traceback
                st.code(traceback.format_exc())
                return
    else:
        albums = st.session_state["albums_cache"]


    # ── Summary strip ────────────────────────────────────────────────────────
    total = sum(len(v) for v in albums.values())
    st.success(f"✅ {total} images categorized into **{len(albums)} albums** "
               f"using KNN (k={K_NEIGHBOURS}, cosine distance)")


    # Category colour map for badges
    BADGE_COLORS = {
        "🪪 ID Cards":          "#4a90d9",
        "📄 Bills & Receipts":  "#e67e22",
        "📜 Certificates":      "#8e44ad",
        "📝 Notes & Documents": "#27ae60",
        "📊 Charts & Graphs":   "#16a085",
        "👥 People":            "#c0392b",
        "🐾 Animals":           "#d35400",
        "🌿 Nature & Outdoors": "#2ecc71",
        "🏢 Places & Buildings":"#2c3e50",
        "📱 Screenshots & UI":  "#7f8c8d",
        "🖼️ Other":             "#95a5a6",
    }

    # ── Overview bar (quick counts) ──────────────────────────────────────────
    st.markdown("#### 📊 Album Overview")
    overview_cols = st.columns(min(len(albums), 4))
    for i, (cat, imgs) in enumerate(albums.items()):
        with overview_cols[i % 4]:
            color = BADGE_COLORS.get(cat, "#95a5a6")
            st.markdown(
                f'<div style="background:{color};color:white;padding:8px 12px;'
                f'border-radius:8px;text-align:center;margin-bottom:8px;">'
                f'<b>{cat}</b><br/>{len(imgs)} image{"s" if len(imgs) != 1 else ""}'
                f'</div>',
                unsafe_allow_html=True
            )

    st.markdown("---")

    # ── Albums (one expander per category) ──────────────────────────────────
    for cat, imgs in albums.items():
        color = BADGE_COLORS.get(cat, "#95a5a6")
        header = f"{cat} — {len(imgs)} image{'s' if len(imgs) != 1 else ''}"

        with st.expander(header, expanded=True):
            # 3-column gallery grid
            num_cols = 3
            for row_idx in range(0, len(imgs), num_cols):
                cols = st.columns(num_cols)
                for col_idx in range(num_cols):
                    img_idx = row_idx + col_idx
                    if img_idx >= len(imgs):
                        break

                    image_data = imgs[img_idx]
                    image_id   = image_data["image_id"]
                    confidence = image_data.get("category_confidence", 0)
                    conf_pct   = int(confidence * 100)

                    # Confidence badge colour
                    if conf_pct >= 70:
                        conf_badge = f"🟢 {conf_pct}%"
                    elif conf_pct >= 40:
                        conf_badge = f"🟡 {conf_pct}%"
                    else:
                        conf_badge = f"🟠 {conf_pct}%"

                    with cols[col_idx]:
                        image_path = image_data["metadata"].get("image_path", "")
                        if Path(image_path).exists():
                            try:
                                img = Image.open(image_path)
                                st.image(img, use_container_width=True)
                            except:
                                st.info("Preview unavailable")
                        else:
                            st.markdown(
                                f'<div style="background:#f0f0f0;height:120px;'
                                f'display:flex;align-items:center;justify-content:center;'
                                f'border-radius:8px;color:#888;">📄 No file</div>',
                                unsafe_allow_html=True
                            )

                        short_id = image_id[:14] + "…" if len(image_id) > 14 else image_id
                        st.markdown(f"**{conf_badge}** · `{short_id}`")

                        # Quick detail dropdown
                        detail = st.selectbox(
                            "Info",
                            ["Summary", "OCR Text", "Structured"],
                            key=f"album_{image_id}_{img_idx}",
                            label_visibility="collapsed"
                        )
                        if detail == "Summary":
                            with st.expander("📝", expanded=True):
                                st.write(image_data.get("compressed_summary", "—"))
                        elif detail == "OCR Text":
                            with st.expander("📄", expanded=True):
                                ocr = image_data["metadata"].get("raw_ocr_text", "")
                                st.text(ocr if ocr else "No text detected")
                        elif detail == "Structured":
                            with st.expander("📊", expanded=True):
                                try:
                                    st.json(json.loads(
                                        image_data["metadata"].get("structured_summary_json", "{}")
                                    ))
                                except:
                                    st.info("Not available")

                        st.markdown("---")


if __name__ == "__main__":
    main()
