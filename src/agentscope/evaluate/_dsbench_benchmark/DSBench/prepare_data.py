import os
import zipfile
import shutil
from huggingface_hub import hf_hub_download

def prepare_dsbench_data():
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    print(f"Base Directory: {BASE_DIR}")
    
    # Set HF Mirror
    os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

    # --- Data Analysis Track ---
    da_dir = os.path.join(BASE_DIR, "data_analysis")
    da_zip = os.path.join(da_dir, "data_old.zip")
    da_data_dir = os.path.join(da_dir, "data")
    
    print(f"\n--- Checking Data Analysis Track ---")
    if os.path.exists(da_data_dir):
        print(f"Data directory already exists at: {da_data_dir}")
    elif os.path.exists(da_zip):
        print(f"Found archive: {da_zip}")
        print("Extracting...")
        try:
            with zipfile.ZipFile(da_zip, 'r') as zip_ref:
                zip_ref.extractall(da_dir)
            
            # Check what was extracted
            extracted_data_old = os.path.join(da_dir, "data_old")
            extracted_data = os.path.join(da_dir, "data")

            if os.path.exists(extracted_data_old) and not os.path.exists(extracted_data):
                print(f"Renaming {extracted_data_old} to {extracted_data}")
                os.rename(extracted_data_old, extracted_data)
            elif os.path.exists(extracted_data):
                print(f"Extracted directly to {extracted_data}")
            else:
                print("Warning: Extraction finished but expected 'data' or 'data_old' directory not found immediately. Checking subdirectories...")
            
            # Clean up __MACOSX if exists
            macosx_dir = os.path.join(da_dir, "__MACOSX")
            if os.path.exists(macosx_dir):
                shutil.rmtree(macosx_dir)
                print("Removed __MACOSX directory.")

        except Exception as e:
            print(f"Error extracting {da_zip}: {e}")
    else:
        print(f"No data archive found at {da_zip} and no existing data directory.")

    # Verification for Data Analysis
    if os.path.exists(da_data_dir):
        task_folders = [f for f in os.listdir(da_data_dir) if os.path.isdir(os.path.join(da_data_dir, f))]
        print(f"SUCCESS: Found {len(task_folders)} task folders in {da_data_dir}")
    else:
        print("FAILURE: Data Analysis data directory not found.")

    # --- Data Modeling Track ---
    dm_dir = os.path.join(BASE_DIR, "data_modeling")
    dm_data_dir = os.path.join(dm_dir, "data")
    dm_zip = os.path.join(dm_dir, "data.zip")
    
    print(f"\n--- Checking Data Modeling Track ---")
    
    # Download if missing
    if not os.path.exists(dm_data_dir) and not os.path.exists(dm_zip):
        print("Downloading data_modeling/data.zip from HuggingFace (Mirror)...")
        try:
            file_path = hf_hub_download(
                repo_id="liqiang888/DSBench",
                filename="data_modeling/data.zip",
                repo_type="dataset",
                local_dir=BASE_DIR, # Downloads to BASE_DIR/data_modeling/data.zip because filename includes dir
                local_dir_use_symlinks=False
            )
            print(f"Downloaded to {file_path}")
        except Exception as e:
            print(f"Error downloading data: {e}")

    if os.path.exists(dm_data_dir):
        print(f"Data directory exists at: {dm_data_dir}")
    elif os.path.exists(dm_zip):
        print(f"Found archive: {dm_zip}")
        print("Extracting...")
        try:
            with zipfile.ZipFile(dm_zip, 'r') as zip_ref:
                zip_ref.extractall(dm_dir)
            print(f"Extracted to {dm_dir}")
            
            # Clean up __MACOSX if exists
            macosx_dir = os.path.join(dm_dir, "__MACOSX")
            if os.path.exists(macosx_dir):
                shutil.rmtree(macosx_dir)
                print("Removed __MACOSX directory.")
                
        except Exception as e:
            print(f"Error extracting {dm_zip}: {e}")
    else:
        print(f"No 'data' directory found in {dm_dir} and no data.zip found.")

    # Verification for Data Modeling
    if os.path.exists(dm_data_dir):
        # Data Modeling structure validation
        answers_dir = os.path.join(dm_data_dir, "answers")
        task_dir = os.path.join(dm_data_dir, "task")
        data_json_path = os.path.join(dm_dir, "data.json")
        
        if os.path.exists(answers_dir) and os.path.exists(task_dir) and os.path.exists(data_json_path):
            import json
            
            # Load expected tasks from data.json
            expected_tasks = set()
            try:
                with open(data_json_path, 'r') as f:
                    for line in f:
                        if line.strip():
                            entry = json.loads(line)
                            expected_tasks.add(entry['name'])
                print(f"Loaded {len(expected_tasks)} expected tasks from data.json")
            except Exception as e:
                print(f"Error reading data.json: {e}")
                expected_tasks = set()

            # Get actual files
            actual_tasks = set(f.replace('.txt', '') for f in os.listdir(task_dir) if f.endswith('.txt'))
            actual_answers = set(f for f in os.listdir(answers_dir) if not f.startswith('.'))

            # Verify consistency
            missing_answers = expected_tasks - actual_answers
            missing_tasks_files = expected_tasks - actual_tasks
            
            if not missing_answers and not missing_tasks_files:
                print("SUCCESS: All tasks defined in data.json have corresponding task files and answers.")
                print(f"  - Validated Pairs: {len(expected_tasks)}")
                
                # Check for extras
                extra_tasks = actual_tasks - expected_tasks
                if extra_tasks:
                    print(f"  - Note: Found {len(extra_tasks)} extra task files not in data.json (likely unused/deprecated).")
                
                extra_answers = actual_answers - expected_tasks
                if extra_answers:
                     print(f"  - Note: Found {len(extra_answers)} extra answer folders not in data.json.")
                
                print("Data preparation complete.")
            else:
                print("FAILURE: Data inconsistency detected.")
                if missing_answers:
                    print(f"  - Missing Answers for: {missing_answers}")
                if missing_tasks_files:
                    print(f"  - Missing Task Files for: {missing_tasks_files}")

        else:
            print(f"FAILURE: Essential directories or data.json missing in {dm_data_dir}")
            print(f"  - answers exists: {os.path.exists(answers_dir)}")
            print(f"  - task exists: {os.path.exists(task_dir)}")
            print(f"  - data.json exists: {os.path.exists(data_json_path)}")
    else:
        print("FAILURE: Data Modeling data directory not found.")

if __name__ == "__main__":
    prepare_dsbench_data()
