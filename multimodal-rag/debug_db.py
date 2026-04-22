"""Debug script to check DB state"""
import sys
sys.path.insert(0, '.')

try:
    from src.database import VectorDatabase
    import config
    print('DB path:', config.CHROMA_DB_PATH)
    db = VectorDatabase(config.CHROMA_DB_PATH)
    count = db.collection.count()
    print('collection.count():', count)
    imgs = db.list_all_images()
    print('list_all_images() returned:', len(imgs))
    if imgs:
        print('First ID:', imgs[0]['image_id'])
        print('Has embedding:', imgs[0].get('embedding') is not None)
    else:
        print('NO IMAGES returned - checking raw query...')
        raw = db.collection.get(include=['metadatas'])
        print('Raw get() IDs:', len(raw['ids']))
except Exception as e:
    import traceback
    traceback.print_exc()
