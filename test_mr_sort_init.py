from argparse import Namespace

from tracker.mr_sort.mr_sort import BoTSORT


args = Namespace(
    track_high_thresh=0.6,
    track_low_thresh=0.1,
    new_track_thresh=0.7,
    track_buffer=30,
    proximity_thresh=0.5,
    appearance_thresh=0.25,
    cmc_method="none",
    name="MR-SORT-Test",
    ablation=False,
    mot20=False,
    match_thresh=0.8,
)

tracker = BoTSORT(args, frame_rate=30)

print("========== MR-SORT INITIALIZATION ==========")
print("SURF Extractor :", type(tracker.surf_extractor).__name__)
print("VLAD Encoder   :", type(tracker.vlad_encoder).__name__)
print("Spatial Validator:", type(tracker.spatial_validator).__name__)
print("Threshold      :", tracker.spatial_validator.threshold)
print("MR-SORT berhasil diinisialisasi!")