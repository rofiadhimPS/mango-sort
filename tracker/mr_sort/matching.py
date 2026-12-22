import numpy as np
import scipy
import lap
from scipy.spatial.distance import cdist

from cython_bbox import bbox_overlaps as bbox_ious
from tracker import kalman_filter


def merge_matches(m1, m2, shape):
    O, P, Q = shape

    m1 = np.asarray(m1, dtype=int).reshape(-1, 2)
    m2 = np.asarray(m2, dtype=int).reshape(-1, 2)

    M1 = scipy.sparse.coo_matrix(
        (np.ones(len(m1)), (m1[:, 0], m1[:, 1])),
        shape=(O, P)
    )

    M2 = scipy.sparse.coo_matrix(
        (np.ones(len(m2)), (m2[:, 0], m2[:, 1])),
        shape=(P, Q)
    )

    mask = M1 @ M2

    match = list(zip(*mask.nonzero()))

    unmatched_O = tuple(set(range(O)) - {i for i, j in match})
    unmatched_Q = tuple(set(range(Q)) - {j for i, j in match})

    return match, unmatched_O, unmatched_Q


def _indices_to_matches(cost_matrix, indices, thresh):
    cost_matrix = np.asarray(cost_matrix)
    indices = np.asarray(indices, dtype=int).reshape(-1, 2)

    if len(indices) == 0:
        return (
            np.empty((0, 2), dtype=int),
            tuple(range(cost_matrix.shape[0])),
            tuple(range(cost_matrix.shape[1]))
        )

    matched_cost = cost_matrix[indices[:, 0], indices[:, 1]]
    matched_mask = matched_cost <= thresh

    matches = indices[matched_mask]

    unmatched_a = tuple(
        set(range(cost_matrix.shape[0])) - set(matches[:, 0])
    )

    unmatched_b = tuple(
        set(range(cost_matrix.shape[1])) - set(matches[:, 1])
    )

    return matches, unmatched_a, unmatched_b


def linear_assignment(cost_matrix, thresh):
    cost_matrix = np.asarray(cost_matrix, dtype=np.float64)

    if cost_matrix.ndim != 2:
        raise ValueError("cost_matrix must be a 2-dimensional array")

    if cost_matrix.size == 0:
        return (
            np.empty((0, 2), dtype=int),
            tuple(range(cost_matrix.shape[0])),
            tuple(range(cost_matrix.shape[1]))
        )

    if not np.all(np.isfinite(cost_matrix)):
        cost_matrix = np.where(
            np.isfinite(cost_matrix),
            cost_matrix,
            thresh + 1e5
        )

    cost, x, y = lap.lapjv(
        cost_matrix,
        extend_cost=True,
        cost_limit=thresh
    )

    matches = np.asarray(
        [[ix, mx] for ix, mx in enumerate(x) if mx >= 0],
        dtype=int
    ).reshape(-1, 2)

    unmatched_a = np.where(x < 0)[0]
    unmatched_b = np.where(y < 0)[0]

    return matches, unmatched_a, unmatched_b


def ious(atlbrs, btlbrs):
    """
    Compute IoU between two sets of bounding boxes.

    Bounding box format:
        [x1, y1, x2, y2]
    """

    atlbrs = np.asarray(atlbrs, dtype=np.float64).reshape(-1, 4)
    btlbrs = np.asarray(btlbrs, dtype=np.float64).reshape(-1, 4)

    ious = np.zeros(
        (len(atlbrs), len(btlbrs)),
        dtype=np.float64
    )

    if ious.size == 0:
        return ious

    ious = bbox_ious(
        np.ascontiguousarray(atlbrs),
        np.ascontiguousarray(btlbrs)
    )

    return ious


def tlbr_expand(tlbr, scale=1.2):
    tlbr = np.asarray(tlbr, dtype=np.float64).copy()

    if tlbr.shape != (4,):
        raise ValueError("tlbr must contain exactly 4 coordinates")

    if scale <= 0:
        raise ValueError("scale must be greater than 0")

    w = tlbr[2] - tlbr[0]
    h = tlbr[3] - tlbr[1]

    half_scale = 0.5 * (scale - 1.0)

    tlbr[0] -= half_scale * w
    tlbr[1] -= half_scale * h
    tlbr[2] += half_scale * w
    tlbr[3] += half_scale * h

    return tlbr


def iou_distance(atracks, btracks):
    """
    Compute cost based on IoU.
    """

    if len(atracks) == 0 or len(btracks) == 0:
        return np.zeros(
            (len(atracks), len(btracks)),
            dtype=np.float64
        )

    if isinstance(atracks[0], (np.ndarray, list, tuple)):
        atlbrs = atracks
    else:
        atlbrs = [track.tlbr for track in atracks]

    if isinstance(btracks[0], (np.ndarray, list, tuple)):
        btlbrs = btracks
    else:
        btlbrs = [track.tlbr for track in btracks]

    _ious = ious(atlbrs, btlbrs)

    cost_matrix = 1 - _ious

    return cost_matrix


def v_iou_distance(atracks, btracks):
    """
    Compute cost based on IoU
    :type atracks: list[STrack]
    :type btracks: list[STrack]

    :rtype cost_matrix np.ndarray
    """

    if (len(atracks)>0 and isinstance(atracks[0], np.ndarray)) or (len(btracks) > 0 and isinstance(btracks[0], np.ndarray)):
        atlbrs = atracks
        btlbrs = btracks
    else:
        atlbrs = [track.tlwh_to_tlbr(track.pred_bbox) for track in atracks]
        btlbrs = [track.tlwh_to_tlbr(track.pred_bbox) for track in btracks]
    _ious = ious(atlbrs, btlbrs)
    cost_matrix = 1 - _ious

    return cost_matrix


def embedding_distance(tracks, detections, metric='cosine'):
    cost_matrix = np.zeros(
        (len(tracks), len(detections)),
        dtype=np.float64
    )

    if cost_matrix.size == 0:
        return cost_matrix

    for i, track in enumerate(tracks):
        for j, detection in enumerate(detections):

            track_feat = track.smooth_feat
            det_feat = detection.curr_feat

            # Feature unavailable
            if track_feat is None or det_feat is None:
                cost_matrix[i, j] = np.inf
                continue

            track_feat = np.asarray(track_feat)
            det_feat = np.asarray(det_feat)

            # Invalid feature
            if (
                not np.all(np.isfinite(track_feat))
                or not np.all(np.isfinite(det_feat))
            ):
                cost_matrix[i, j] = np.inf
                continue

            # Different feature dimensions
            if track_feat.size != det_feat.size:
                cost_matrix[i, j] = np.inf
                continue

            # Zero vector
            if (
                np.linalg.norm(track_feat) < 1e-12
                or np.linalg.norm(det_feat) < 1e-12
            ):
                cost_matrix[i, j] = np.inf
                continue

            distance = cdist(
                track_feat.reshape(1, -1),
                det_feat.reshape(1, -1),
                metric=metric
            )[0, 0]

            if not np.isfinite(distance):
                cost_matrix[i, j] = np.inf
            else:
                cost_matrix[i, j] = max(0.0, distance)

    return cost_matrix

def vlad_distance(tracks, detections):
    """
    Calculate appearance distance using SURF-VLAD features.
    """
    distances = embedding_distance(
        tracks,
        detections,
        metric='cosine'
    )

    if distances.size > 0:
        valid = distances[np.isfinite(distances)]

        if valid.size > 0:
            print(
                f"[VLAD Distance] "
                f"Min: {valid.min():.4f} | "
                f"Mean: {valid.mean():.4f} | "
                f"Max: {valid.max():.4f}"
            )

    return distances

def vlad_candidates(tracks, detections, appearance_thresh):
    """
    Generate candidate track-detection pairs using SURF-VLAD distance.
    This function does not perform Hungarian assignment.
    """

    distances = vlad_distance(tracks, detections)

    if distances.size == 0:
        return [], distances

    # Mengikuti konvensi threshold BoT-SORT sebelumnya:
    # VLAD distance dibagi 2 sebelum dibandingkan
    # dengan appearance_thresh.
    max_distance = appearance_thresh * 2.0

    valid_mask = (
        np.isfinite(distances)
        & (distances <= max_distance)
    )

    candidate_indices = np.argwhere(valid_mask)

    candidates = [
        (int(track_idx), int(det_idx))
        for track_idx, det_idx in candidate_indices
    ]

    print(
        f"[VLAD Candidates] "
        f"Total: {distances.size} | "
        f"Candidates: {len(candidates)} | "
        f"Rejected by Appearance: {distances.size - len(candidates)}"
    )

    return candidates, distances

def fuse_iou_vlad_validated(iou_cost, vlad_cost, validated_mask):
    """
    Combine IoU and SURF-VLAD costs.

    Only pairs accepted by Spatial Validation
    are allowed to participate in Hungarian Matching.
    """

    if iou_cost.shape != vlad_cost.shape:
        raise ValueError(
            "IoU and VLAD cost matrices must have the same shape"
        )

    if iou_cost.shape != validated_mask.shape:
        raise ValueError(
            "Cost matrices and validation mask must have the same shape"
        )

    combined_cost = np.full(
        iou_cost.shape,
        np.inf,
        dtype=np.float64
    )

    valid = (
        validated_mask
        & np.isfinite(iou_cost)
        & np.isfinite(vlad_cost)
    )

    if not np.any(valid):
        return combined_cost

    # Convert distance into similarity
    iou_similarity = 1.0 - iou_cost
    vlad_similarity = 1.0 - (vlad_cost / 2.0)

    # Combine IoU and VLAD similarity
    combined_similarity = (
        vlad_similarity * (1.0 + iou_similarity) / 2.0
    )

    combined_cost[valid] = (
        1.0 - combined_similarity[valid]
    )

    return combined_cost
    
def gate_cost_matrix(kf, cost_matrix, tracks, detections, only_position=False):
    if cost_matrix.size == 0:
        return cost_matrix

    gating_dim = 2 if only_position else 4
    gating_threshold = kalman_filter.chi2inv95[gating_dim]

    measurements = np.asarray([det.to_xywh() for det in detections])

    for row, track in enumerate(tracks):
        gating_distance = kf.gating_distance(
            track.mean,
            track.covariance,
            measurements,
            only_position
        )

        cost_matrix[row, gating_distance > gating_threshold] = np.inf

    return cost_matrix


def fuse_iou(cost_matrix, tracks, detections):
    if cost_matrix.size == 0:
        return cost_matrix

    reid_sim = 1 - cost_matrix

    iou_dist = iou_distance(tracks, detections)
    iou_sim = 1 - iou_dist

    fuse_sim = reid_sim * (1 + iou_sim) / 2

    fuse_cost = 1 - fuse_sim

    return fuse_cost


def fuse_score(cost_matrix, detections):
    if cost_matrix.size == 0:
        return cost_matrix
    iou_sim = 1 - cost_matrix
    det_scores = np.array([det.score for det in detections])
    det_scores = np.expand_dims(det_scores, axis=0).repeat(cost_matrix.shape[0], axis=0)
    fuse_sim = iou_sim * det_scores
    fuse_cost = 1 - fuse_sim
    return fuse_cost