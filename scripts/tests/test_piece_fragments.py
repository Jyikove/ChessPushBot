import json
from pathlib import Path
import unittest

from chessbot.yolo import join_split_piece_boxes, suppress_top_fragments


def detection(box, confidence):
    return {"class": 0, "box": box, "confidence": confidence}


class PieceFragmentsTest(unittest.TestCase):
    def setUp(self):
        config = Path(__file__).resolve().parents[1] / "config" / "policy.json"
        self.settings = json.loads(config.read_text())["detector_top_fragment_filter"]

    def test_stacked_face_and_body_form_one_box(self):
        face = detection([347, 201, 448, 228], .56)
        rim = detection([408, 208, 451, 228], .27)
        body = detection([369, 220, 454, 262], .31)
        neighbor = detection([451, 206, 541, 246], .79)
        self.assertEqual(suppress_top_fragments([face, rim, body, neighbor], **self.settings),
                         [detection([347, 201, 454, 262], .56), neighbor])

    def test_two_disjoint_details_on_one_face_are_removed(self):
        full_piece = detection([238, 217, 374, 290], .918)
        left_detail = detection([256, 218, 314, 236], .436)
        right_detail = detection([310, 221, 363, 239], .444)
        self.assertEqual(suppress_top_fragments([full_piece, left_detail, right_detail],
                                                **self.settings), [full_piece])

    def test_wide_box_with_two_independent_pieces_preserves_both(self):
        pile = detection([40, 195, 290, 275], .9)
        left_piece = detection([47, 200, 153, 249], .83)
        right_piece = detection([175, 201, 281, 249], .82)
        candidates = [pile, left_piece, right_piece]
        self.assertEqual(suppress_top_fragments(candidates, **self.settings), candidates)

    def test_close_chess_pieces_with_independent_detections_remain_separate(self):
        rear = detection([439, 190, 528, 212], .62)
        front = detection([451, 206, 541, 246], .79)
        self.assertEqual(join_split_piece_boxes([rear, front]), [rear, front])

    def test_ambiguous_lower_fragment_is_not_joined(self):
        face = detection([347, 201, 448, 228], .56)
        bodies = [detection([369, 220, 454, 262], .31),
                  detection([365, 219, 453, 261], .30)]
        self.assertEqual(join_split_piece_boxes([face, *bodies]), [face, *bodies])
