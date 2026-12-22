import motmetrics as mm
import numpy as np
from collections import defaultdict

# NumPy 2.x compatibility for motmetrics
if not hasattr(np, "asfarray"):
    np.asfarray = lambda a, dtype=np.float64: np.asarray(
        a, dtype=dtype
    )


# =================================
# CONFIGURATION
# =================================

GT_FILE = "videos/gt-03.txt"
PRED_FILE = "outputs/bot_sort_mot/bot_sort_results.txt"

IOU_THRESHOLD = 0.5


# =================================
# LOAD MOT FILE
# =================================

def load_mot_file(path):

    data = defaultdict(list)

    with open(path, "r") as file:

        for line in file:

            row = line.strip().split(",")

            frame = int(row[0])
            track_id = int(row[1])

            x = float(row[2])
            y = float(row[3])
            w = float(row[4])
            h = float(row[5])

            data[frame].append({
                "id": track_id,
                "bbox": [x, y, w, h]
            })

    return data


# =================================
# LOAD DATA
# =================================

gt_data = load_mot_file(GT_FILE)
pred_data = load_mot_file(PRED_FILE)

frames = sorted(set(gt_data) | set(pred_data))

acc = mm.MOTAccumulator(auto_id=False)


# =================================
# EVALUATION
# =================================

for frame in frames:

    gt_objects = gt_data.get(frame, [])
    pred_objects = pred_data.get(frame, [])

    gt_ids = [obj["id"] for obj in gt_objects]
    pred_ids = [obj["id"] for obj in pred_objects]

    gt_boxes = np.array(
        [obj["bbox"] for obj in gt_objects],
        dtype=float
    ).reshape(-1, 4)

    pred_boxes = np.array(
        [obj["bbox"] for obj in pred_objects],
        dtype=float
    ).reshape(-1, 4)

    distances = mm.distances.iou_matrix(
        gt_boxes,
        pred_boxes,
        max_iou=1.0 - IOU_THRESHOLD
    )

    acc.update(
        gt_ids,
        pred_ids,
        distances,
        frameid=frame
    )


# =================================
# COMPUTE METRICS
# =================================

mh = mm.metrics.create()

summary = mh.compute(
    acc,
    metrics=[
        "num_frames",
        "num_objects",
        "num_predictions",
        "num_matches",
        "num_switches",
        "num_false_positives",
        "num_misses",
        "mota",
        "motp",
        "idf1",
        "idtp",
        "idfp",
        "idfn",
        "mostly_tracked",
        "mostly_lost"
    ],
    name="BoT-SORT"
)

# =================================
# COUNT UNIQUE IDs
# =================================

unique_ids = len({
    obj["id"]
    for objects in pred_data.values()
    for obj in objects
})

# =================================
# DISPLAY RESULTS
# =================================

print("\n========== BOT-SORT EVALUATION ==========")

print(
    mm.io.render_summary(
        summary,
        formatters=mh.formatters,
        namemap=mm.io.motchallenge_metric_names
    )
)

print(f"\nUnique IDs : {unique_ids}")

# =================================
# SAVE RESULTS
# =================================

output_path = "outputs/bot_sort_mot/bot_sort_evaluation.txt"

with open(output_path, "w") as file:

    file.write(
        mm.io.render_summary(
            summary,
            formatters=mh.formatters,
            namemap=mm.io.motchallenge_metric_names
        )
    )

print(f"\nEvaluation saved: {output_path}")