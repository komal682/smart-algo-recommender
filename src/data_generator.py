import numpy as np
import os
import random

def create_dataset(size, uniqueness, sortedness, folder, reverse_chance=0.2):
    """
    Generates a dataset with specific characteristics.
    """
    num_unique = int(size * uniqueness)
    pool = np.arange(max(1, num_unique))

    if len(pool) > 0:
        data = np.random.choice(pool, size=size, replace=True)
    else:
        data = np.zeros(size, dtype=int)

    num_sorted = int(size * sortedness)
    if num_sorted > 0:
        data[:num_sorted] = np.sort(data[:num_sorted])
        if random.random() < reverse_chance:
             data[:num_sorted] = data[:num_sorted][::-1]

    np.random.shuffle(data)

    filename = f"dataset_s{size}_u{uniqueness:.3f}_o{sortedness:.3f}.csv"
    filepath = os.path.join(folder, filename)
    np.savetxt(filepath, data, fmt='%d')
    return filename

def main():
    """Main function to generate a highly diverse and targeted range of datasets."""
    print("Starting final, aggressive data generation...")
    output_folder = os.path.join("data", "generated_datasets")
    os.makedirs(output_folder, exist_ok=True)

    scenarios = []

    # --- Scenario 1: MASSIVE PUSH FOR INSERTION SORT ---
    # Very small arrays (insertion sort's best case)
    print("Generating 300 scenarios for small arrays...")
    for _ in range(300):
        scenarios.append({"size": random.randint(10, 200), "uniqueness": round(random.uniform(0.1, 1.0), 2), "sortedness": round(random.uniform(0.0, 1.0), 2)})
    
    # Almost-sorted arrays (insertion sort's other best case)
    print("Generating 300 scenarios for almost-sorted arrays...")
    for _ in range(300):
        scenarios.append({"size": random.randint(200, 2000), "uniqueness": round(random.uniform(0.4, 1.0), 2), "sortedness": round(random.uniform(0.95, 1.0), 2)})

    # --- Scenario 2: Maintain MERGE SORT Data ---
    print("Generating 150 scenarios for low-uniqueness arrays (merge)...")
    for _ in range(150):
        scenarios.append({"size": random.randint(1000, 10000), "uniqueness": round(random.uniform(0.01, 0.3), 2), "sortedness": round(random.uniform(0.0, 0.5), 2)})
        
    # --- Scenario 3: Maintain QUICK SORT Data ---
    print("Generating 150 scenarios for large, random arrays (quick)...")
    for _ in range(150):
        scenarios.append({"size": random.randint(5000, 15000), "uniqueness": round(random.uniform(0.7, 1.0), 2), "sortedness": round(random.uniform(0.0, 0.3), 2)})

    print(f"\nGenerated a total of {len(scenarios)} scenarios. Creating datasets...")
    for params in scenarios:
        create_dataset(params["size"], params["uniqueness"], params["sortedness"], output_folder)

    print("\nFinal data generation complete.")


if __name__ == "__main__":
    main()
