import pandas as pd
import os
import re

def main():
    """
    This script processes the performance log to create a clean dataset for ML training.
    It identifies the fastest algorithm for each dataset, filters out rare winners,
    and uses the remaining data as features (X) and labels (y).
    """
    print("Starting ML dataset preparation...")

    # --- Path Setup ---
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    data_path = os.path.join(project_root, "data")
    log_filepath = os.path.join(data_path, "algo_performance_log.csv")
    
    # --- Data Loading ---
    print(f"Loading performance log from: {log_filepath}")
    try:
        log_df = pd.read_csv(log_filepath)
    except FileNotFoundError:
        print(f"Error: The log file was not found at {log_filepath}")
        print("Please run src/log_performance.py first to generate the log.")
        return

    # --- Data Processing ---
    print("Finding the best performing algorithm for each dataset...")
    best_algos_df = log_df.loc[log_df.groupby('filename')['time_ms'].idxmin()]

    # --- Feature and Label Creation ---
    print("\nExtracting features from all valid filenames...")
    
    regex = re.compile(r"dataset_s(\d+)_u([\d\.]+)_o([\d\.]+)\.csv")

    features_list = []
    successful_indices = [] 

    for index, row in best_algos_df.iterrows():
        fname = row['filename']
        match = regex.search(fname)
        if match:
            size, unique_ratio, sortedness = match.groups()
            features_list.append({
                'size': int(size),
                'unique_ratio': float(unique_ratio),
                'sortedness': float(sortedness)
            })
            successful_indices.append(index)

    # Create the initial feature and label DataFrames from successfully parsed files
    X_unfiltered = pd.DataFrame(features_list)
    y_unfiltered = best_algos_df.loc[successful_indices]['algorithm'].reset_index(drop=True)
    
    # Combine them temporarily for easy filtering
    combined_df = pd.concat([X_unfiltered, y_unfiltered.rename('algorithm')], axis=1)

    # --- NEW: Filter out rare classes AFTER feature extraction ---
    print("\nIntermediate class distribution (before filtering):")
    print(combined_df['algorithm'].value_counts())

    value_counts = combined_df['algorithm'].value_counts()
    min_samples_threshold = 10 
    to_remove = value_counts[value_counts < min_samples_threshold].index
    
    if not to_remove.empty:
        print(f"\nRemoving rare classes with fewer than {min_samples_threshold} samples: {list(to_remove)}")
        # Filter the combined dataframe
        final_df = combined_df[~combined_df['algorithm'].isin(to_remove)]
    else:
        final_df = combined_df

    # --- Create final X and y ---
    X = final_df[['size', 'unique_ratio', 'sortedness']]
    y = final_df['algorithm']

    print(f"\nCreated final dataset with {len(X)} samples.")
    print("\nFinal class distribution in the dataset (y):")
    print(y.value_counts())
    
    # --- Saving the Datasets ---
    x_path = os.path.join(data_path, "X.csv")
    y_path = os.path.join(data_path, "y.csv")

    print(f"\nSaving features to {x_path}")
    X.to_csv(x_path, index=False)

    print(f"Saving labels to {y_path}")
    y.to_csv(y_path, index=False)

    print("\nML dataset preparation complete!")


if __name__ == "__main__":
    main()
