import json
import unittest
from unittest.mock import Mock

from secom import SeCom


def response(*spans):
    rows = [
        json.dumps(
            {
                "segment_id": i,
                "start_exchange_number": start,
                "end_exchange_number": end,
                "num_exchanges": count,
            }
        )
        for i, (start, end, count) in enumerate(spans)
    ]
    return "<segmentation>\n" + "\n".join(rows) + "\n</segmentation>"


class SegmentTest(unittest.TestCase):
    def setUp(self):
        self.manager = SeCom.__new__(SeCom)
        self.manager.segment_prompt = "{text_to_be_segmented}"
        self.session = ["a", "b", "c", "d", "e"]

    def test_valid_segments_preserve_model_boundaries(self):
        self.manager.segmentor = Mock(return_value=response((0, 1, 2), (2, 4, 3)))
        self.assertEqual(
            self.manager.segment([self.session]), [["a", "b"], ["c", "d", "e"]]
        )

    def test_invalid_segments_fall_back_for_the_whole_session(self):
        cases = {
            "missing tail": response((0, 1, 2), (2, 3, 2)),
            "past end": response((0, 1, 2), (2, 5, 4)),
            "zero length": response((0, -1, 0), (0, 4, 5)),
            "negative length": response((0, -2, -1), (-1, 4, 6)),
            "fractional length": response((0, 1, 2.5), (2, 4, 3)),
            "boolean length": response((0, 0, True), (1, 4, 4)),
            "overlap": response((0, 1, 2), (1, 3, 3)),
            "gap": response((0, 1, 2), (3, 5, 3)),
            "wrong end": response((0, 2, 2), (2, 4, 3)),
            "missing tags": "no segmentation",
        }
        for name, result in cases.items():
            with self.subTest(name=name):
                self.manager.segmentor = Mock(return_value=result)
                self.assertEqual(
                    self.manager.segment([self.session]), [["a", "b", "c"], ["d", "e"]]
                )

    def test_count_only_output_still_works(self):
        self.manager.segmentor = Mock(
            return_value='<segmentation>{"num_exchanges":"2"}\n'
            '{"num_exchanges":3}</segmentation>'
        )
        self.assertEqual(
            self.manager.segment([self.session]), [["a", "b"], ["c", "d", "e"]]
        )

    def test_bad_session_does_not_discard_valid_sessions(self):
        self.manager.segmentor = Mock(
            side_effect=[response((0, 1, 2)), response((0, 0, 1), (1, 1, 1))]
        )
        self.assertEqual(
            self.manager.segment([self.session, ["f", "g"]]),
            [["a", "b", "c"], ["d", "e"], ["f"], ["g"]],
        )
