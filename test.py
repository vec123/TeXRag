import os
db_path = "./scientific_rag_db"
print(f"Checking directory: {os.path.abspath(db_path)}")
if os.path.exists(db_path):
    print("Folders inside:", os.listdir(db_path))
else:
    print("Database directory does not exist!")