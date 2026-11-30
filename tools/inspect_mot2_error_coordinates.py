import csv
from pathlib import Path

OUTPUT_DIR = Path("outputs/mot2_vlad")

FEATURE_FILE = OUTPUT_DIR / "vlad_features.csv"
ERROR_FILE = OUTPUT_DIR / "spatial_validation/spatial_errors.csv"

with open(FEATURE_FILE, newline="") as f:
    features = list(csv.DictReader(f))

with open(ERROR_FILE, newline="") as f:
    errors = list(csv.DictReader(f))


def show_object(index):
    row = features[index]

    return (
        f"ID={row['track_id']}, "
        f"Center=({(float(row['x1']) + float(row['x2'])) / 2:.1f}, "
        f"{(float(row['y1']) + float(row['y2'])) / 2:.1f}), "
        f"BBox=({row['x1']}, {row['y1']}, "
        f"{row['x2']}, {row['y2']})"
    )


print("========== ERROR COORDINATE ANALYSIS ==========")

for i, error in enumerate(errors, start=1):

    print(
        f"\n{i}. Frame {error['frame_before']} "
        f"-> {error['frame_after']}"
    )

    print("A sebelum :", show_object(int(error["object_a_index"])))
    print("A sesudah :", show_object(int(error["matched_a_index"])))

    print("Neighbor sebelum :", show_object(int(error["neighbor_index"])))
    print("Neighbor sesudah :", show_object(int(error["matched_neighbor_index"])))