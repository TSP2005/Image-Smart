"""
KNN Image Categorizer - Automatic Image Categorization using K-Nearest Neighbours
Classifies images into albums by finding the nearest category prototype embedding
"""

import logging
import numpy as np
from typing import Dict, List, Any, Tuple
from sklearn.neighbors import KNeighborsClassifier

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Category Definitions
# Each category has multiple descriptive text prototypes that represent
# what that category "looks like" in text. The embedding model converts
# these into vectors and KNN uses them as training data.
# ─────────────────────────────────────────────────────────────────────────────
CATEGORY_PROTOTYPES: Dict[str, List[str]] = {
    "🪪 ID Cards": [
        "employee ID card with name photo and company logo",
        "identification card with employee number and badge",
        "staff ID card showing name designation and organization",
        "company identity card with photograph and QR code",
        "personal identification badge with organization details",
    ],
    "📄 Bills & Receipts": [
        "bill invoice with amount due and payment details",
        "receipt showing items purchased total amount and date",
        "invoice document with line items subtotal and tax",
        "purchase receipt from store with prices and total",
        "electricity water gas bill with bill number and payment amount",
    ],
    "📜 Certificates": [
        "certificate of completion with official signature and seal",
        "award certificate with recipient name and organization",
        "diploma or degree certificate from educational institution",
        "achievement certificate with date and issuing authority",
        "professional certification document with credentials",
    ],
    "📝 Notes & Documents": [
        "handwritten notes with text and diagrams on paper",
        "notebook page with written content and headings",
        "document with printed text paragraphs and sections",
        "letter or memo with formal text and signature",
        "form or application with fields and written content",
    ],
    "📊 Charts & Graphs": [
        "bar chart or pie chart with data visualization and legend",
        "graph showing trends lines and numerical data",
        "flowchart or diagram with boxes arrows and labels",
        "presentation slide with charts data and analysis",
        "infographic with statistics numbers and visual data",
    ],
    "👥 People": [
        "photo of person or people standing or sitting",
        "portrait photograph showing human face and body",
        "group photo with multiple people smiling",
        "person working at desk or in office environment",
        "human photograph showing face expression and clothing",
    ],
    "🐾 Animals": [
        "photograph of cat dog or other pet animal",
        "animal photograph showing fur paws and body",
        "wildlife or domestic animal in natural setting",
        "bird fish or other creature in photograph",
        "pet animal sitting or playing indoors or outdoors",
    ],
    "🌿 Nature & Outdoors": [
        "outdoor photograph showing trees grass and sky",
        "landscape with mountains rivers or forests",
        "nature scene with plants flowers and vegetation",
        "outdoor scenery with natural environment and wildlife",
        "park garden or natural outdoor setting photograph",
    ],
    "🏢 Places & Buildings": [
        "photograph of building office or indoor space",
        "room interior with furniture and decoration",
        "outdoor location showing street buildings or architecture",
        "workplace office or commercial establishment",
        "indoor or outdoor place photograph with environment",
    ],
    "📱 Screenshots & UI": [
        "screenshot of computer screen or mobile application",
        "software user interface with buttons and menus",
        "mobile app screenshot with icons and text",
        "website or application screenshot showing interface",
        "digital screen capture with software content",
    ],
    "🖼️ Other": [
        "miscellaneous image not fitting other categories",
        "general photograph or image document",
        "unclassified image content",
    ],
}

CATEGORY_NAMES = list(CATEGORY_PROTOTYPES.keys())


class ImageCategorizer:
    """
    KNN-based image categorizer using prototype embeddings.

    How it works:
    1. At init: embed all prototype descriptions for each category → training data
    2. Fit a KNN classifier on these prototype embeddings with category labels
    3. For each image: take its stored embedding → predict nearest category
    """

    def __init__(self, embedding_generator, k: int = 3):
        """
        Args:
            embedding_generator: EmbeddingGenerator instance (reuse existing model)
            k: Number of neighbours to consider (default 3)
        """
        self.embedder = embedding_generator
        self.k = k
        self.knn: KNeighborsClassifier | None = None
        self.category_names = CATEGORY_NAMES

        self._build_knn()

    def _build_knn(self):
        """Build and fit the KNN classifier on category prototype embeddings"""
        logger.info("Building KNN classifier with category prototypes...")

        X_train = []  # prototype embeddings
        y_train = []  # category labels

        for category, prototypes in CATEGORY_PROTOTYPES.items():
            embeddings = self.embedder.generate_embeddings(prototypes)
            for emb in embeddings:
                X_train.append(emb)
                y_train.append(category)

        X_train = np.array(X_train)
        y_train = np.array(y_train)

        # Use cosine distance for text embeddings
        self.knn = KNeighborsClassifier(
            n_neighbors=min(self.k, len(X_train)),
            metric="cosine",
            algorithm="brute",   # required for cosine metric
            weights="distance",  # closer neighbours count more
        )
        self.knn.fit(X_train, y_train)

        logger.info(
            f"KNN classifier built: {len(X_train)} prototypes, "
            f"{len(CATEGORY_NAMES)} categories, k={self.k}"
        )

    def classify_image(self, image_embedding: List[float]) -> Tuple[str, float]:
        """
        Classify a single image into a category.

        Args:
            image_embedding: The image's stored embedding vector (list or ndarray)

        Returns:
            (category_name, confidence_0_to_1)
        """
        emb = np.array(image_embedding).reshape(1, -1)
        predicted_category = self.knn.predict(emb)[0]

        # Confidence = inverse of average distance to k nearest of predicted class
        distances, _ = self.knn.kneighbors(emb, n_neighbors=self.k)
        avg_distance = float(np.mean(distances[0]))
        import math
        confidence = math.exp(-avg_distance)  # → 0..1

        return predicted_category, round(confidence, 3)

    def categorize_all(
        self,
        images: List[Dict[str, Any]],
        db=None,
        force_reclassify: bool = False
    ) -> Dict[str, List[Dict]]:
        """
        Categorize all images into albums.
        - Skips images that already have a stored category (unless force_reclassify=True)
        - Saves new categories persistently back to ChromaDB via db.save_category()
        
        Args:
            images: list of image dicts from VectorDatabase.list_all_images()
            db: VectorDatabase instance (needed to save categories)
            force_reclassify: If True, re-run KNN even for already-categorised images

        Returns:
            Dict mapping category_name → list of image dicts
        """
        albums: Dict[str, List[Dict]] = {cat: [] for cat in CATEGORY_NAMES}
        newly_classified = 0

        for image in images:
            metadata = image.get("metadata", {})
            stored_cat = metadata.get("category")
            stored_conf = metadata.get("category_confidence", 0.0)

            # Use stored category if available
            if stored_cat and stored_cat in CATEGORY_NAMES and not force_reclassify:
                image["category"] = stored_cat
                image["category_confidence"] = float(stored_conf)
            else:
                # Run KNN and persist result
                embedding = image.get("embedding")
                if embedding is None:
                    category, confidence = "🖼️ Other", 0.0
                else:
                    category, confidence = self.classify_image(embedding)

                image["category"] = category
                image["category_confidence"] = confidence

                # Save persistently so we never reclassify on next load
                if db is not None:
                    db.save_category(image["image_id"], category, confidence)
                newly_classified += 1

            albums[image["category"]].append(image)

        # Remove empty categories
        albums = {k: v for k, v in albums.items() if v}

        total = sum(len(v) for v in albums.values())
        logger.info(
            f"Categorized {total} images into {len(albums)} albums "
            f"({newly_classified} newly classified, rest from stored metadata)"
        )
        return albums

    def categorize_new_image(self, image: Dict[str, Any], db=None) -> str:
        """
        Classify a single newly-uploaded image and persist its category.
        Call this right after process_image() completes.

        Args:
            image: image dict with 'image_id' and 'embedding' keys
            db: VectorDatabase instance for persisting the result

        Returns:
            category name string
        """
        embedding = image.get("embedding")
        if embedding is None:
            category, confidence = "🖼️ Other", 0.0
        else:
            emb = embedding.tolist() if hasattr(embedding, "tolist") else embedding
            category, confidence = self.classify_image(emb)

        if db is not None:
            db.save_category(image["image_id"], category, confidence)

        logger.info(f"New image {image['image_id']} → {category} ({confidence:.2f})")
        return category

