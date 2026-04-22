"""
Quick script to clear the ChromaDB database and start fresh
"""

import shutil
from pathlib import Path

# Path to ChromaDB
db_path = Path("data/chromadb")

if db_path.exists():
    print(f"Removing old database at: {db_path}")
    shutil.rmtree(db_path)
    print("✅ Database cleared!")
else:
    print("Database doesn't exist yet")

print("\n📝 Next steps:")
print("1. Reload your Streamlit app (press R)")
print("2. Go to 📤 Upload Image tab")
print("3. Re-upload your images")
print("4. Images will now be stored permanently with correct paths!")
