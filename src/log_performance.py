import glob
import pandas as pd
import os

# Go up one directory to be able to import from src
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Correctly import the new function name
from src.algorithm_runner import measure_all_algorithms

# Get a list of all generated dataset files
files = glob.glob('data/generated_datasets/*.csv')
all_results = []

print(f"Found {len(files)} datasets to benchmark...")

# Loop through each file
for i, f in enumerate(files):
    try:
        # 1. Read the data from the CSV into a numpy array
        data_array = pd.read_csv(f, header=None).values.flatten()
        
        if data_array.size == 0:
            print(f"⚠️ Skipping empty file: {f}")
            continue

        # 2. Call the function with the data array
        performance_dict = measure_all_algorithms(data_array)
        
        # 3. Process the results dictionary for logging
        for algo_name, time_taken in performance_dict.items():
            all_results.append({
                "filename": f,
                "size": len(data_array),
                "algorithm": algo_name,
                "time_ms": time_taken
            })
        
        # Optional: Print progress
        print(f"  Processed {i+1}/{len(files)}: {os.path.basename(f)}")

    except pd.errors.EmptyDataError:
        print(f"⚠️ Skipping empty file: {f}")
    except Exception as e:
        print(f"❌ Error processing {f}: {e}")

# Create the final DataFrame and save it
df = pd.DataFrame(all_results)
df.to_csv("data/algo_performance_log.csv", index=False)

print("\n✅ Performance logging complete!")