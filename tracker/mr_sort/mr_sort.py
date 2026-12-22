import cv2
import matplotlib.pyplot as plt
import numpy as np
from collections import deque

from pathlib import Path

from tracker.mr_sort.surf_extractor import SURFExtractor
from tracker.mr_sort.vlad_encoder import VLADEEncoder
from tracker.mr_sort.spatial_validator import SpatialValidator

from tracker.mr_sort import matching
from tracker.gmc import GMC
from tracker.basetrack import BaseTrack, TrackState
from tracker.kalman_filter import KalmanFilter

class STrack(BaseTrack):
    shared_kalman = KalmanFilter()

    def __init__(self, tlwh, score, feat=None, feat_history=50):

        # wait activate
        self._tlwh = np.asarray(tlwh, dtype=np.float64)
        self.kalman_filter = None
        self.mean, self.covariance = None, None
        self.is_activated = False

        self.score = score
        self.tracklet_len = 0

        self.smooth_feat = None
        self.curr_feat = None

        self.features = deque([], maxlen=feat_history)
        self.alpha = 0.9

        if feat is not None:
            self.update_features(feat)

    def update_features(self, feat):
        feat = np.asarray(feat, dtype=np.float32).copy()

        norm = np.linalg.norm(feat)

        if norm < 1e-12:
            return

        feat /= norm

        self.curr_feat = feat

        if self.smooth_feat is None:
            self.smooth_feat = feat.copy()
        else:
            self.smooth_feat = (
                self.alpha * self.smooth_feat
                + (1 - self.alpha) * feat
            )

        smooth_norm = np.linalg.norm(self.smooth_feat)

        if smooth_norm > 1e-12:
            self.smooth_feat /= smooth_norm

        self.features.append(feat)

    def predict(self):
        mean_state = self.mean.copy()
        if self.state != TrackState.Tracked:
            mean_state[6] = 0
            mean_state[7] = 0

        self.mean, self.covariance = self.kalman_filter.predict(mean_state, self.covariance)

    @staticmethod
    def multi_predict(stracks):
        if len(stracks) > 0:
            multi_mean = np.asarray([st.mean.copy() for st in stracks])
            multi_covariance = np.asarray([st.covariance for st in stracks])
            for i, st in enumerate(stracks):
                if st.state != TrackState.Tracked:
                    multi_mean[i][6] = 0
                    multi_mean[i][7] = 0
            multi_mean, multi_covariance = STrack.shared_kalman.multi_predict(multi_mean, multi_covariance)
            for i, (mean, cov) in enumerate(zip(multi_mean, multi_covariance)):
                stracks[i].mean = mean
                stracks[i].covariance = cov

    @staticmethod
    def multi_gmc(stracks, H=np.eye(2, 3)):
        if len(stracks) == 0:
            return

        R = H[:2, :2]
        t = H[:2, 2]

        # Transformasi posisi dan ukuran bounding box
        J = np.zeros((4, 4), dtype=np.float64)
        J[:2, :2] = R
        J[2:, 2:] = np.abs(R)

        # Transformasi seluruh state: posisi dan kecepatan
        J8x8 = np.kron(np.eye(2), J)

        for track in stracks:
            mean = track.mean.copy()
            covariance = track.covariance.copy()

            # Transformasi posisi dan ukuran
            mean[:4] = J @ mean[:4]
            mean[:2] += t

            # Transformasi kecepatan
            mean[4:] = J @ mean[4:]

            # Transformasi covariance
            covariance = J8x8 @ covariance @ J8x8.T

            track.mean = mean
            track.covariance = covariance

    def activate(self, kalman_filter, frame_id):
        """Start a new tracklet"""
        self.kalman_filter = kalman_filter
        self.track_id = self.next_id()

        self.mean, self.covariance = self.kalman_filter.initiate(self.tlwh_to_xywh(self._tlwh))

        self.tracklet_len = 0
        self.state = TrackState.Tracked
        if frame_id == 1:
            self.is_activated = True
        self.frame_id = frame_id
        self.start_frame = frame_id

    def re_activate(self, new_track, frame_id, new_id=False):

        self.mean, self.covariance = self.kalman_filter.update(self.mean, self.covariance, self.tlwh_to_xywh(new_track.tlwh))
        if new_track.curr_feat is not None:
            self.update_features(new_track.curr_feat)
        self.tracklet_len = 0
        self.state = TrackState.Tracked
        self.is_activated = True
        self.frame_id = frame_id
        if new_id:
            self.track_id = self.next_id()
        self.score = new_track.score

    def update(self, new_track, frame_id):
        """
        Update a matched track
        :type new_track: STrack
        :type frame_id: int
        :type update_feature: bool
        :return:
        """
        self.frame_id = frame_id
        self.tracklet_len += 1

        new_tlwh = new_track.tlwh

        self.mean, self.covariance = self.kalman_filter.update(self.mean, self.covariance, self.tlwh_to_xywh(new_tlwh))

        if new_track.curr_feat is not None:
            self.update_features(new_track.curr_feat)

        self.state = TrackState.Tracked
        self.is_activated = True

        self.score = new_track.score

    @property
    def tlwh(self):
        """Get current position in bounding box format `(top left x, top left y,
                width, height)`.
        """
        if self.mean is None:
            return self._tlwh.copy()
        ret = self.mean[:4].copy()
        ret[:2] -= ret[2:] / 2
        return ret

    @property
    def tlbr(self):
        """Convert bounding box to format `(min x, min y, max x, max y)`, i.e.,
        `(top left, bottom right)`.
        """
        ret = self.tlwh.copy()
        ret[2:] += ret[:2]
        return ret

    @property
    def xywh(self):
        """Convert bounding box to format `(min x, min y, max x, max y)`, i.e.,
        `(top left, bottom right)`.
        """
        ret = self.tlwh.copy()
        ret[:2] += ret[2:] / 2.0
        return ret

    @staticmethod
    def tlwh_to_xyah(tlwh):
        """Convert bounding box to format `(center x, center y, aspect ratio,
        height)`, where the aspect ratio is `width / height`.
        """
        ret = np.asarray(tlwh).copy()
        ret[:2] += ret[2:] / 2
        ret[2] /= ret[3]
        return ret

    @staticmethod
    def tlwh_to_xywh(tlwh):
        """Convert bounding box to format `(center x, center y, width,
        height)`.
        """
        ret = np.asarray(tlwh).copy()
        ret[:2] += ret[2:] / 2
        return ret

    def to_xywh(self):
        return self.tlwh_to_xywh(self.tlwh)

    @staticmethod
    def tlbr_to_tlwh(tlbr):
        ret = np.asarray(tlbr).copy()
        ret[2:] -= ret[:2]
        return ret

    @staticmethod
    def tlwh_to_tlbr(tlwh):
        ret = np.asarray(tlwh).copy()
        ret[2:] += ret[:2]
        return ret

    def __repr__(self):
        return 'OT_{}_({}-{})'.format(self.track_id, self.start_frame, self.end_frame)


class BoTSORT(object):
    def __init__(self, args, frame_rate=30):

        self.tracked_stracks = []  # type: list[STrack]
        self.lost_stracks = []  # type: list[STrack]
        self.removed_stracks = []  # type: list[STrack]
        BaseTrack.clear_count()

        self.frame_id = 0
        self.args = args

        self.track_high_thresh = args.track_high_thresh
        self.track_low_thresh = args.track_low_thresh
        self.new_track_thresh = args.new_track_thresh

        self.buffer_size = int(frame_rate / 30.0 * args.track_buffer)
        self.max_time_lost = self.buffer_size
        self.kalman_filter = KalmanFilter()

        # Association thresholds
        self.proximity_thresh = args.proximity_thresh
        self.appearance_thresh = args.appearance_thresh

        self.gmc = GMC(method=args.cmc_method, verbose=[args.name, args.ablation])

        # MR-SORT components
        codebook_path = (
            Path(__file__).resolve().parents[2]
            / "models"
            / "vlad"
            / "surf_vlad_k64.npz"
        )

        self.surf_extractor = SURFExtractor()
        self.vlad_encoder = VLADEEncoder(codebook_path)
        self.spatial_validator = SpatialValidator(threshold=5.0)

    def update(self, output_results, img):
        self.frame_id += 1
        activated_starcks = []
        refind_stracks = []
        lost_stracks = []
        removed_stracks = []

        if len(output_results):
            if output_results.shape[1] == 5:
                scores = output_results[:, 4]
                bboxes = output_results[:, :4]
                classes = output_results[:, -1]
            else:
                scores = output_results[:, 4] * output_results[:, 5]
                bboxes = output_results[:, :4]  # x1y1x2y2
                classes = output_results[:, -1]

            # Remove bad detections
            lowest_inds = scores > self.track_low_thresh
            bboxes = bboxes[lowest_inds]
            scores = scores[lowest_inds]
            classes = classes[lowest_inds]

            # Find high threshold detections
            remain_inds = scores > self.args.track_high_thresh
            dets = bboxes[remain_inds]
            scores_keep = scores[remain_inds]
            classes_keep = classes[remain_inds]

        else:
            bboxes = []
            scores = []
            classes = []
            dets = []
            scores_keep = []
            classes_keep = []

        '''Extract SURF descriptors and encode to VLAD'''
        features_keep = []

        for bbox in dets:
            descriptors = self.surf_extractor.extract(img, bbox)
            vlad_vector = self.vlad_encoder.encode(descriptors)

            if np.linalg.norm(vlad_vector) > 1e-12:
                features_keep.append(vlad_vector)
            else:
                features_keep.append(None)

        if len(dets) > 0:
            detections = [
                STrack(STrack.tlbr_to_tlwh(tlbr), s, f)
                for tlbr, s, f in zip(dets, scores_keep, features_keep)
            ]

            valid_features = sum(
                det.curr_feat is not None
                for det in detections
            )

            print(
                f"[MR-SORT FEATURE] "
                f"Frame: {self.frame_id} | "
                f"Detections: {len(detections)} | "
                f"Valid VLAD: {valid_features} | "
                f"Missing VLAD: {len(detections) - valid_features}",
                flush=True
            )
        else:
            detections = []

        ''' Add newly detected tracklets to tracked_stracks'''
        unconfirmed = []
        tracked_stracks = []  # type: list[STrack]
        for track in self.tracked_stracks:
            if not track.is_activated:
                unconfirmed.append(track)
            else:
                tracked_stracks.append(track)

        ''' Step 2: First association, with high score detection boxes'''
        strack_pool = joint_stracks(tracked_stracks, self.lost_stracks)

        # Simpan posisi track dari frame sebelumnya
        # Harus dilakukan SEBELUM Kalman dan GMC memperbarui posisi.
        previous_track_boxes = [
            track.tlbr.copy() for track in strack_pool
        ]

        previous_boxes_by_id = {
            track.track_id: box
            for track, box in zip(strack_pool, previous_track_boxes)
        }

        # Prediksi posisi untuk frame sekarang
        STrack.multi_predict(strack_pool)

        warp = self.gmc.apply(img, dets)
        STrack.multi_gmc(strack_pool, warp)
        STrack.multi_gmc(unconfirmed, warp)

        # Associate with high score detection boxes
        # =====================================
        # First Association:
        # VLAD Candidates -> Spatial Validation
        # -> IoU + VLAD Fusion -> Hungarian
        # =====================================

        # Step 1: Calculate IoU distance
        ious_dists = matching.iou_distance(
            strack_pool,
            detections
        )

        # Proximity mask berdasarkan IoU distance asli
        if not self.args.mot20:
            ious_dists_mask = (
                ious_dists > self.proximity_thresh
            )
        else:
            ious_dists_mask = np.zeros_like(
                ious_dists,
                dtype=bool
            )

        # Fuse detection confidence into IoU cost
        if not self.args.mot20:
            ious_dists = matching.fuse_score(
                ious_dists,
                detections
            )

        # Step 2: Generate VLAD candidates
        candidate_pairs, vlad_raw_dists = matching.vlad_candidates(
            strack_pool,
            detections,
            self.appearance_thresh
        )

        # Normalize VLAD distance
        vlad_dists = vlad_raw_dists / 2.0

        # Step 3: Apply proximity constraint to VLAD candidates
        candidate_pairs = [
            (track_idx, det_idx)
            for track_idx, det_idx in candidate_pairs
            if not ious_dists_mask[track_idx, det_idx]
        ]

        print(
            f"[MR-SORT VLAD] "
            f"Candidates after Proximity: {len(candidate_pairs)}"
        )

        # Step 4: Spatial Validation terhadap kandidat VLAD
        accepted_vlad, rejected_vlad = (
            self.spatial_validator.validate_vlad_candidates(
                previous_track_boxes,
                [det.tlbr for det in detections],
                candidate_pairs,
                vlad_raw_dists
            )
        )

        # Step 5: Build validated VLAD cost matrix
        # Semua pasangan awalnya tidak memberikan kontribusi VLAD.
        validated_vlad_dists = np.ones_like(
            vlad_dists,
            dtype=np.float64
        )

        # Hanya kandidat yang lolos Spatial Validation
        # yang boleh memberikan kontribusi appearance.
        for track_idx, det_idx in accepted_vlad:

            distance = vlad_dists[track_idx, det_idx]

            if np.isfinite(distance):
                validated_vlad_dists[track_idx, det_idx] = distance

        # Step 6: IoU + validated VLAD fusion
        dists = np.minimum(
            ious_dists,
            validated_vlad_dists
        )

        # Step 7: Hungarian matching
        matches, u_track, u_detection = matching.linear_assignment(
            dists,
            thresh=self.args.match_thresh
        )

        print(
            f"[MR-SORT First Association] "
            f"VLAD Accepted: {len(accepted_vlad)} | "
            f"VLAD Rejected: {len(rejected_vlad)} | "
            f"Hungarian Matches: {len(matches)} | "
            f"Unmatched Tracks: {len(u_track)} | "
            f"Unmatched Detections: {len(u_detection)}"
        )

        # Step 8: Update accepted Hungarian assignments
        for itracked, idet in matches:

            track = strack_pool[itracked]
            det = detections[idet]

            if track.state == TrackState.Tracked:

                track.update(
                    det,
                    self.frame_id
                )

                activated_starcks.append(track)

            else:

                track.re_activate(
                    det,
                    self.frame_id,
                    new_id=False
                )

                refind_stracks.append(track)

        ''' Step 3: Second association, with low score detection boxes'''
        if len(scores):
            inds_high = scores < self.args.track_high_thresh
            inds_low = scores > self.args.track_low_thresh
            inds_second = np.logical_and(inds_low, inds_high)
            dets_second = bboxes[inds_second]
            scores_second = scores[inds_second]
            classes_second = classes[inds_second]
        else:
            dets_second = []
            scores_second = []
            classes_second = []

        # association the untrack to the low score detections
        if len(dets_second) > 0:
            '''Detections'''
            # Extract SURF descriptors and encode low-score detections to VLAD
            features_second = []

            for bbox in dets_second:
                descriptors = self.surf_extractor.extract(img, bbox)
                vlad_vector = self.vlad_encoder.encode(descriptors)

                if np.linalg.norm(vlad_vector) > 1e-12:
                    features_second.append(vlad_vector)
                else:
                    features_second.append(None)

            detections_second = [
                STrack(STrack.tlbr_to_tlwh(tlbr), score, feature)
                for tlbr, score, feature in zip(
                    dets_second,
                    scores_second,
                    features_second
                )
            ]
        else:
            detections_second = []

        r_tracked_stracks = [strack_pool[i] for i in u_track if strack_pool[i].state == TrackState.Tracked]

        # =====================================
        # Second Association: IoU -> VLAD -> Spatial Validation
        # =====================================

        # Step 1: IoU-based Hungarian matching
        ious_dists = matching.iou_distance(
            r_tracked_stracks,
            detections_second
        )

        matches, u_track, u_detection_second = matching.linear_assignment(
            ious_dists,
            thresh=0.5
        )

        # Step 2: VLAD appearance validation
        vlad_dists = matching.vlad_distance(
            r_tracked_stracks,
            detections_second
        )

        accepted_vlad = []
        rejected_vlad = []

        for itracked, idet in matches:
            distance = vlad_dists[itracked, idet]

            if not np.isfinite(distance):
                rejected_vlad.append((itracked, idet))
                continue

            if distance <= self.appearance_thresh * 2.0:
                accepted_vlad.append((itracked, idet))
            else:
                rejected_vlad.append((itracked, idet))

        print(
            f"[Spatial Debug] "
            f"Previous Tracks: {len(previous_boxes_by_id)} | "
            f"Second Association Tracks: {len(r_tracked_stracks)}"
        )
        # Step 3: Spatial validation
        accepted_matches, rejected_spatial = (
            self.spatial_validator.validate_vlad_candidates(
                [previous_boxes_by_id[track.track_id] for track in r_tracked_stracks],
                [det.tlbr for det in detections_second],
                accepted_vlad,
                vlad_dists
            )
        )

        # Combine rejected matches
        rejected_matches = rejected_vlad + rejected_spatial

        if rejected_matches:
            u_track = np.concatenate((
                u_track,
                np.array([i for i, _ in rejected_matches], dtype=int)
            ))

            u_detection_second = np.concatenate((
                u_detection_second,
                np.array([j for _, j in rejected_matches], dtype=int)
            ))

        matches = accepted_matches

        print(
            f"[MR-SORT Second Association] "
            f"IoU: {len(matches) + len(rejected_matches)} | "
            f"VLAD Rejected: {len(rejected_vlad)} | "
            f"Spatial Rejected: {len(rejected_spatial)} | "
            f"Accepted: {len(matches)}"
        )
        
        for itracked, idet in matches:
            track = r_tracked_stracks[itracked]
            det = detections_second[idet]
            if track.state == TrackState.Tracked:
                track.update(det, self.frame_id)
                activated_starcks.append(track)
            else:
                track.re_activate(det, self.frame_id, new_id=False)
                refind_stracks.append(track)

        for it in u_track:
            track = r_tracked_stracks[it]
            if not track.state == TrackState.Lost:
                track.mark_lost()
                lost_stracks.append(track)

        '''Deal with unconfirmed tracks, usually tracks with only one beginning frame'''
        detections = [detections[i] for i in u_detection]
        ious_dists = matching.iou_distance(unconfirmed, detections)
        ious_dists_mask = (ious_dists > self.proximity_thresh)
        if not self.args.mot20:
            ious_dists = matching.fuse_score(ious_dists, detections)

        # VLAD appearance distance
        vlad_dists = matching.vlad_distance(unconfirmed, detections)

        vlad_dists = vlad_dists / 2.0
        vlad_dists[vlad_dists > self.appearance_thresh] = 1.0
        vlad_dists[ious_dists_mask] = 1.0

        dists = np.minimum(ious_dists, vlad_dists)

        matches, u_unconfirmed, u_detection = matching.linear_assignment(dists, thresh=0.7)
        for itracked, idet in matches:
            unconfirmed[itracked].update(detections[idet], self.frame_id)
            activated_starcks.append(unconfirmed[itracked])
        for it in u_unconfirmed:
            track = unconfirmed[it]
            track.mark_removed()
            removed_stracks.append(track)

        """ Step 4: Init new stracks"""
        for inew in u_detection:
            track = detections[inew]
            if track.score < self.new_track_thresh:
                continue

            track.activate(self.kalman_filter, self.frame_id)
            activated_starcks.append(track)

        """ Step 5: Update state"""
        for track in self.lost_stracks:
            if self.frame_id - track.end_frame > self.max_time_lost:
                track.mark_removed()
                removed_stracks.append(track)

        """ Merge """
        self.tracked_stracks = [t for t in self.tracked_stracks if t.state == TrackState.Tracked]
        self.tracked_stracks = joint_stracks(self.tracked_stracks, activated_starcks)
        self.tracked_stracks = joint_stracks(self.tracked_stracks, refind_stracks)
        self.lost_stracks = sub_stracks(self.lost_stracks, self.tracked_stracks)
        self.lost_stracks.extend(lost_stracks)
        self.lost_stracks = sub_stracks(self.lost_stracks, self.removed_stracks)
        self.removed_stracks.extend(removed_stracks)
        self.tracked_stracks, self.lost_stracks = remove_duplicate_stracks(self.tracked_stracks, self.lost_stracks)

        # output_stracks = [track for track in self.tracked_stracks if track.is_activated]
        output_stracks = [track for track in self.tracked_stracks]


        return output_stracks


def joint_stracks(tlista, tlistb):
    exists = {}
    res = []
    for t in tlista:
        exists[t.track_id] = 1
        res.append(t)
    for t in tlistb:
        tid = t.track_id
        if not exists.get(tid, 0):
            exists[tid] = 1
            res.append(t)
    return res


def sub_stracks(tlista, tlistb):
    stracks = {}
    for t in tlista:
        stracks[t.track_id] = t
    for t in tlistb:
        tid = t.track_id
        if stracks.get(tid, 0):
            del stracks[tid]
    return list(stracks.values())


def remove_duplicate_stracks(stracksa, stracksb):
    pdist = matching.iou_distance(stracksa, stracksb)
    pairs = np.where(pdist < 0.15)
    dupa, dupb = list(), list()
    for p, q in zip(*pairs):
        timep = stracksa[p].frame_id - stracksa[p].start_frame
        timeq = stracksb[q].frame_id - stracksb[q].start_frame
        if timep > timeq:
            dupb.append(q)
        else:
            dupa.append(p)
    resa = [t for i, t in enumerate(stracksa) if not i in dupa]
    resb = [t for i, t in enumerate(stracksb) if not i in dupb]
    return resa, resb
