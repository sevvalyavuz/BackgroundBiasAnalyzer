import unittest

from experiments.dataset_experiment import _make_dataset_result_row


class DatasetConfidencePrecisionTests(unittest.TestCase):
    def test_confidence_fields_keep_full_precision_in_result_row(self):
        original_scores = {
            "class-original": 0.87654321,
            "class-true": 0.7654321,
        }
        altered_scores = {
            "class-original": 0.81234567,
            "class-new": 0.7001234,
            "class-true": 0.7123456,
        }

        row = _make_dataset_result_row(
            image_path="val/class/image.jpg",
            image_id="class/image.jpg",
            true_label="class-true",
            background_name="Beyaz",
            original_results=[{
                "class": "class-original",
                "confidence": original_scores["class-original"],
            }],
            original_scores=original_scores,
            altered_results=[{
                "class": "class-new",
                "confidence": altered_scores["class-new"],
            }],
            altered_scores=altered_scores,
            true_category="class-true",
            mask_diagnostics={},
        )

        expected_fields = {
            "Orijinal güven (%)": 87.654321,
            "Yeni güven (%)": 70.01234,
            "Gerçek sınıfın orijinal güveni (%)": 76.54321,
            "Gerçek sınıfın yeni güveni (%)": 71.23456,
            "Gerçek sınıf güven düşüşü (yüzde puan)": 5.30865,
            "Orijinal tahmin güven düşüşü (yüzde puan)": 6.419754,
        }

        for field_name, expected_value in expected_fields.items():
            with self.subTest(field=field_name):
                self.assertAlmostEqual(
                    row[field_name],
                    expected_value,
                    places=10,
                )
                self.assertNotEqual(
                    row[field_name],
                    round(expected_value, 2),
                )


if __name__ == "__main__":
    unittest.main()
