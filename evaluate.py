import motmetrics as mm
import numpy as np
import pandas as pd

from pathlib import Path
from collections import defaultdict
from scipy.optimize import linear_sum_assignment


# ============================================================
# 1. CONFIGURATION
# ============================================================

GT_FILE = Path("videos/gt-03.txt")

OUTPUT_DIR = Path("outputs/bot_sort_mot3-2")

EVALUATION_DIR = OUTPUT_DIR / "evaluation"

IOU_THRESHOLD = 0.5


MODELS = {
    "YOLOv8": OUTPUT_DIR / "yolov8" / "bot_sort_results.txt",
    "YOLO11": OUTPUT_DIR / "yolov11" / "bot_sort_results.txt",
    "YOLO26": OUTPUT_DIR / "yolov26" / "bot_sort_results.txt",
}


# NumPy compatibility
if not hasattr(np, "asfarray"):
    np.asfarray = lambda a, dtype=np.float64: np.asarray(
        a,
        dtype=dtype
    )


# ============================================================
# 2. LOAD MOT FILE
# ============================================================

def load_mot_file(path):

    data = defaultdict(list)

    if not path.exists():
        raise FileNotFoundError(
            f"File tidak ditemukan: {path}"
        )

    with open(path, "r") as file:

        for line_number, line in enumerate(file, start=1):

            line = line.strip()

            if not line:
                continue

            row = line.split(",")

            if len(row) < 6:
                continue

            frame = int(float(row[0]))
            track_id = int(float(row[1]))

            x, y, w, h = map(float, row[2:6])

            data[frame].append({
                "id": track_id,
                "bbox": [x, y, w, h]
            })

    return data


# ============================================================
# 3. COUNT TOTAL BOUNDING BOX
# ============================================================

def count_total_bbox(data):

    return sum(
        len(objects)
        for objects in data.values()
    )


# ============================================================
# 4. COUNT UNIQUE ID
# ============================================================

def count_unique_ids(data):

    unique_ids = {
        obj["id"]
        for objects in data.values()
        for obj in objects
    }

    return len(unique_ids)


# ============================================================
# 5. CALCULATE MATCHED UNIQUE ID
# ============================================================

def calculate_matched_unique_ids(
    gt_data,
    pred_data,
    iou_threshold=0.5
):

    gt_ids = sorted({
        obj["id"]
        for objects in gt_data.values()
        for obj in objects
    })

    pred_ids = sorted({
        obj["id"]
        for objects in pred_data.values()
        for obj in objects
    })

    if not gt_ids or not pred_ids:
        return 0

    gt_id_to_index = {
        track_id: index
        for index, track_id in enumerate(gt_ids)
    }

    pred_id_to_index = {
        track_id: index
        for index, track_id in enumerate(pred_ids)
    }

    # Global ID co-occurrence matrix
    co_occurrence = np.zeros(
        (len(gt_ids), len(pred_ids)),
        dtype=np.int64
    )

    frames = sorted(
        set(gt_data.keys()) | set(pred_data.keys())
    )

    for frame in frames:

        gt_objects = gt_data.get(frame, [])
        pred_objects = pred_data.get(frame, [])

        if not gt_objects or not pred_objects:
            continue

        gt_boxes = np.array([
            obj["bbox"]
            for obj in gt_objects
        ]).reshape(-1, 4)

        pred_boxes = np.array([
            obj["bbox"]
            for obj in pred_objects
        ]).reshape(-1, 4)

        distances = mm.distances.iou_matrix(
            gt_boxes,
            pred_boxes,
            max_iou=1 - iou_threshold
        )

        valid = np.isfinite(distances)

        if not valid.any():
            continue

        cost = np.where(
            valid,
            distances,
            1e6
        )

        row_indices, col_indices = linear_sum_assignment(
            cost
        )

        for gt_index, pred_index in zip(
            row_indices,
            col_indices
        ):

            if not valid[gt_index, pred_index]:
                continue

            gt_id = gt_objects[gt_index]["id"]
            pred_id = pred_objects[pred_index]["id"]

            gt_global_index = gt_id_to_index[gt_id]
            pred_global_index = pred_id_to_index[pred_id]

            co_occurrence[
                gt_global_index,
                pred_global_index
            ] += 1

    # Global Hungarian assignment
    row_indices, col_indices = linear_sum_assignment(
        -co_occurrence
    )

    matched_unique_ids = sum(
        co_occurrence[gt_index, pred_index] > 0
        for gt_index, pred_index in zip(
            row_indices,
            col_indices
        )
    )

    return int(matched_unique_ids)


# ============================================================
# 6. CALCULATE NORMALIZED MAE
# ============================================================

def calculate_nmae(gt_unique_id, pred_unique_id):
    denominator = max(gt_unique_id, pred_unique_id)

    if denominator == 0:
        return 0.0

    return abs(pred_unique_id - gt_unique_id) / denominator


# ============================================================
# 7. EVALUATE ONE MODEL
# ============================================================

def evaluate_model(
    model_name,
    pred_file,
    gt_data
):

    print(f"\nEvaluating {model_name}...")

    # Load predictions
    pred_data = load_mot_file(pred_file)

    # Frames
    frames = sorted(
        set(gt_data.keys()) | set(pred_data.keys())
    )

    # MOT accumulator
    acc = mm.MOTAccumulator(
        auto_id=False
    )

    for frame in frames:

        gt_objects = gt_data.get(frame, [])
        pred_objects = pred_data.get(frame, [])

        gt_ids = [
            obj["id"]
            for obj in gt_objects
        ]

        pred_ids = [
            obj["id"]
            for obj in pred_objects
        ]

        gt_boxes = np.array([
            obj["bbox"]
            for obj in gt_objects
        ]).reshape(-1, 4)

        pred_boxes = np.array([
            obj["bbox"]
            for obj in pred_objects
        ]).reshape(-1, 4)

        distances = mm.distances.iou_matrix(
            gt_boxes,
            pred_boxes,
            max_iou=1 - IOU_THRESHOLD
        )

        acc.update(
            gt_ids,
            pred_ids,
            distances,
            frameid=frame
        )

    # ========================================================
    # MOT METRICS
    # ========================================================

    metrics = [
        "num_frames",
        "num_objects",
        "num_predictions",
        "num_matches",
        "num_switches",
        "num_false_positives",
        "num_misses",
        "mota",
        "idf1",
        "idtp",
        "idfp",
        "idfn",
    ]

    mh = mm.metrics.create()

    summary = mh.compute(
        acc,
        metrics=metrics,
        name=model_name
    )

    result = summary.iloc[0]

    # ========================================================
    # BOUNDING BOX METRICS
    # ========================================================

    gt_bbox = count_total_bbox(gt_data)

    pred_bbox = count_total_bbox(pred_data)

    matched_bbox = int(
        result["num_matches"]
    )

    # ========================================================
    # UNIQUE ID METRICS
    # ========================================================

    gt_unique_id = count_unique_ids(gt_data)

    pred_unique_id = count_unique_ids(pred_data)

    matched_unique_id = calculate_matched_unique_ids(
        gt_data,
        pred_data,
        IOU_THRESHOLD
    )

    # ========================================================
    # NMAE
    # ========================================================

    nmae = calculate_nmae(
        gt_unique_id,
        pred_unique_id
    )

    # ========================================================
    # MOT PERFORMANCE
    # ========================================================

    mota = result["mota"] * 100

    idf1 = result["idf1"] * 100

    # ========================================================
    # RESULT
    # ========================================================

    evaluation_result = {

        "Model": model_name,

        "GT BBox": gt_bbox,

        "Predicted Value": pred_bbox,

        "Matched BBox": matched_bbox,

        "GT Unique ID": gt_unique_id,

        "Predicted Unique ID": pred_unique_id,

        "Matched Unique ID": matched_unique_id,

        "MOTA (%)": mota,

        "IDF1 (%)": idf1,

        "NMAE": nmae,

        "ID Switches": int(
            result["num_switches"]
        ),

        "False Positives": int(
            result["num_false_positives"]
        ),

        "False Negatives": int(
            result["num_misses"]
        ),
    }

    return evaluation_result


# ============================================================
# 8. MAIN PROGRAM
# ============================================================

def main():

    print("=" * 70)
    print("MR-SORT EVALUATION - YOLOv8 vs YOLO11 vs YOLO26")
    print("=" * 70)

    EVALUATION_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    if not GT_FILE.exists():
        raise FileNotFoundError(
            f"Ground Truth tidak ditemukan: {GT_FILE}"
        )

    # Load Ground Truth
    print("\nLoading Ground Truth...")

    gt_data = load_mot_file(GT_FILE)

    gt_bbox = count_total_bbox(gt_data)

    gt_unique_id = count_unique_ids(gt_data)

    print(f"Total GT Bounding Box : {gt_bbox}")
    print(f"Total GT Unique ID    : {gt_unique_id}")

    # Evaluate models
    results = []

    for model_name, pred_file in MODELS.items():

        if not pred_file.exists():

            print(
                f"\n[WARNING] File prediksi {model_name} "
                f"tidak ditemukan: {pred_file}"
            )

            continue

        result = evaluate_model(
            model_name,
            pred_file,
            gt_data
        )

        results.append(result)

    if not results:

        print("\nTidak ada hasil prediksi yang dapat dievaluasi.")

        return

    # ========================================================
    # DISPLAY RESULTS
    # ========================================================

    df = pd.DataFrame(results)

    print("\n")
    print("=" * 125)
    print("HASIL EVALUASI MR-SORT")
    print("=" * 125)

    print(
        df.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print("=" * 125)

    # ========================================================
    # SAVE CSV
    # ========================================================

    csv_path = (
        EVALUATION_DIR / "evaluation_results.csv"
    )

    df.to_csv(
        csv_path,
        index=False
    )

    # ========================================================
    # SAVE TXT
    # ========================================================

    txt_path = (
        EVALUATION_DIR / "evaluation_results.txt"
    )

    with open(txt_path, "w") as file:

        file.write(
            "HASIL EVALUASI MR-SORT\n"
        )

        file.write("=" * 125 + "\n\n")

        file.write(
            df.to_string(
                index=False,
                float_format=lambda x: f"{x:.4f}"
            )
        )

        file.write("\n")

    print("\nEvaluasi selesai.")

    print(f"CSV disimpan : {csv_path}")
    print(f"TXT disimpan : {txt_path}")


# ============================================================
# EXECUTION
# ============================================================

if __name__ == "__main__":

    main()