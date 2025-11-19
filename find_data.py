import os
import sys

def find_hackathon_pack(root="."):
    """Recursively search for Hackathon_data_pack folder."""
    for dirpath, dirs, files in os.walk(root):
        if "Hackathon_data_pack" in dirs:
            data_dir = os.path.join(dirpath, "Hackathon_data_pack", "Hackathon_data_pack")
            if os.path.isdir(data_dir):
                print(f"Found data folder: {data_dir}")
                return os.path.abspath(data_dir)
    print("Hackathon_data_pack not found. Check folder structure.")
    return None

if __name__ == "__main__":
    data_path = find_hackathon_pack(root=".")
    if data_path:
        print(f"\nRun this command:")
        print(f'python scripts/data_loading.py --data-dir "{data_path}" --out-dir ./working')
    else:
        print("\nManual step: Find the folder containing players.csv, player_match_stats.csv, etc.")
        print("Then run: python scripts/data_loading.py --data-dir <your_folder_path> --out-dir ./working")
