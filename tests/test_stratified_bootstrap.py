import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from experiments.metrics import (
    _draw_stratified_image_ids,
    _group_image_rows_by_class,
    _paired_image_groups_by_class,
    _single_model_image_metric_values,
    calculate_background_paired_bootstrap_metrics,
    calculate_bootstrap_metrics,
    calculate_paired_bootstrap_metrics,
    calculate_stratified_background_paired_bootstrap_metrics,
    calculate_stratified_bootstrap_metrics,
    calculate_stratified_paired_bootstrap_metrics,
)


BACKGROUNDS = ["Beyaz", "Siyah", "Yeşil", "Mavi", "Kırmızı", "Gri"]


def make_results(model_shift=0, classes=("sınıf_a", "sınıf_b")):
    rows = []
    for class_index, class_name in enumerate(classes):
        for sample_index in range(3):
            image_id = f"{class_name}/gorsel_{sample_index}"
            original_correct = sample_index % 2 == 0

            for background_index, background in enumerate(BACKGROUNDS):
                altered_correct = (
                    sample_index + background_index + model_shift
                ) % 2 == 0
                rows.append({
                    "Görsel ID": image_id,
                    "Gerçek sınıf": class_name,
                    "Arka plan": background,
                    "Orijinal tahmin doğru mu?": original_correct,
                    "Yeni tahmin doğru mu?": altered_correct,
                    "Tahmin değişti mi?": (
                        altered_correct != original_correct
                    ),
                    "Gerçek sınıf güven düşüşü (yüzde puan)": (
                        class_index * 2 + sample_index - background_index / 2
                    ),
                })

    return pd.DataFrame(rows)


class StratifiedBootstrapTests(unittest.TestCase):
    def setUp(self):
        self.resnet_df = make_results()
        self.vit_df = make_results()
        self.expected_classes = ["sınıf_a", "sınıf_b"]

    def test_draw_keeps_each_stratum_sample_size_and_is_reproducible(self):
        ids_by_class = {
            "sınıf_a": ["a1", "a2", "a3"],
            "sınıf_b": ["b1", "b2"],
        }
        first = _draw_stratified_image_ids(
            ids_by_class,
            np.random.default_rng(17),
        )
        second = _draw_stratified_image_ids(
            ids_by_class,
            np.random.default_rng(17),
        )

        self.assertEqual(first, second)
        self.assertEqual(len(first["sınıf_a"]), 3)
        self.assertEqual(len(first["sınıf_b"]), 2)
        self.assertTrue(set(first["sınıf_a"]).issubset(ids_by_class["sınıf_a"]))
        self.assertTrue(set(first["sınıf_b"]).issubset(ids_by_class["sınıf_b"]))

    def test_image_rows_are_grouped_and_aggregated_as_one_unit(self):
        grouped = _group_image_rows_by_class(
            self.resnet_df,
            expected_classes=self.expected_classes,
        )
        self.assertEqual(len(grouped["sınıf_a"]), 3)
        self.assertTrue(all(len(rows) == 6 for rows in grouped["sınıf_a"].values()))

        image_values = _single_model_image_metric_values(grouped)
        image_id = "sınıf_a/gorsel_0"
        expected_drop = self.resnet_df.loc[
            self.resnet_df["Görsel ID"] == image_id,
            "Gerçek sınıf güven düşüşü (yüzde puan)",
        ].mean()
        self.assertEqual(
            image_values["Mean True-class Confidence Drop (pp)"][
                "sınıf_a"
            ][image_id],
            expected_drop,
        )

    def test_paired_analysis_uses_the_same_common_ids(self):
        paired_ids, resnet_groups, vit_groups = _paired_image_groups_by_class(
            self.resnet_df,
            self.vit_df,
            expected_classes=self.expected_classes,
        )
        self.assertEqual(paired_ids["sınıf_a"], sorted(resnet_groups["sınıf_a"]))
        self.assertEqual(paired_ids["sınıf_a"], sorted(vit_groups["sınıf_a"]))

    def test_general_point_estimates_match_legacy_bootstrap(self):
        legacy = calculate_bootstrap_metrics(
            self.resnet_df,
            iterations=100,
            seed=23,
        ).set_index("Metrik")
        stratified = calculate_stratified_bootstrap_metrics(
            self.resnet_df,
            iterations=100,
            seed=23,
            expected_classes=self.expected_classes,
        ).set_index("Metrik")

        self.assertEqual(list(legacy.index), list(stratified.index))
        pd.testing.assert_series_equal(
            legacy["Ortalama"],
            stratified["Ortalama"],
            check_names=False,
        )

    def test_seed_repeats_stratified_results(self):
        first = calculate_stratified_bootstrap_metrics(
            self.resnet_df,
            iterations=100,
            seed=51,
            expected_classes=self.expected_classes,
        )
        second = calculate_stratified_bootstrap_metrics(
            self.resnet_df,
            iterations=100,
            seed=51,
            expected_classes=self.expected_classes,
        )
        pd.testing.assert_frame_equal(first, second)

    def test_unequal_successful_class_counts_are_not_rebalanced(self):
        uneven = self.resnet_df[
            self.resnet_df["Görsel ID"] != "sınıf_b/gorsel_2"
        ]
        legacy = calculate_bootstrap_metrics(
            uneven,
            iterations=100,
            seed=29,
        ).set_index("Metrik")
        stratified = calculate_stratified_bootstrap_metrics(
            uneven,
            iterations=100,
            seed=29,
            expected_classes=self.expected_classes,
        ).set_index("Metrik")

        self.assertEqual(
            stratified.loc["Altered Accuracy (%)", "Ortalama"],
            legacy.loc["Altered Accuracy (%)", "Ortalama"],
        )

    def test_paired_point_estimates_match_legacy_bootstrap(self):
        vit_df = self.vit_df.copy()
        changed_cell = (
            (vit_df["Görsel ID"] == "sınıf_a/gorsel_0")
            & (vit_df["Arka plan"] == "Beyaz")
        )
        vit_df.loc[changed_cell, "Yeni tahmin doğru mu?"] = False
        vit_df.loc[changed_cell, "Tahmin değişti mi?"] = True
        vit_df.loc[vit_df["Görsel ID"] == "sınıf_a/gorsel_0",
                   "Gerçek sınıf güven düşüşü (yüzde puan)"] += 1

        legacy_overall = calculate_paired_bootstrap_metrics(
            self.resnet_df,
            vit_df,
            iterations=100,
            seed=31,
        ).set_index("Metrik")
        stratified_overall = calculate_stratified_paired_bootstrap_metrics(
            self.resnet_df,
            vit_df,
            iterations=100,
            seed=31,
            expected_classes=self.expected_classes,
        ).set_index("Metrik")
        pd.testing.assert_series_equal(
            legacy_overall["Ortalama fark"],
            stratified_overall["Ortalama fark"],
            check_names=False,
        )

        legacy_background = calculate_background_paired_bootstrap_metrics(
            self.resnet_df,
            vit_df,
            iterations=100,
            seed=31,
        ).set_index(["Arka plan", "Metrik"])
        stratified_background = (
            calculate_stratified_background_paired_bootstrap_metrics(
                self.resnet_df,
                vit_df,
                iterations=100,
                seed=31,
                expected_classes=self.expected_classes,
            ).set_index(["Arka plan", "Metrik"])
        )
        pd.testing.assert_series_equal(
            legacy_background["Ortalama fark"],
            stratified_background["Ortalama fark"],
            check_names=False,
        )

    def test_zero_model_difference_returns_zero_estimate_and_interval(self):
        overall = calculate_stratified_paired_bootstrap_metrics(
            self.resnet_df,
            self.vit_df,
            iterations=100,
            seed=9,
            expected_classes=self.expected_classes,
        )
        by_background = calculate_stratified_background_paired_bootstrap_metrics(
            self.resnet_df,
            self.vit_df,
            iterations=100,
            seed=9,
            expected_classes=self.expected_classes,
        )

        self.assertTrue((overall["Ortalama fark"] == 0).all())
        self.assertTrue((overall["Alt %95 güven sınırı"] == 0).all())
        self.assertTrue((overall["Üst %95 güven sınırı"] == 0).all())
        self.assertEqual(len(by_background), 18)
        self.assertTrue((by_background["Ortalama fark"] == 0).all())

    def test_background_comparisons_share_one_image_draw_per_iteration(self):
        with patch(
            "experiments.metrics._draw_stratified_image_ids",
            wraps=_draw_stratified_image_ids,
        ) as draw_ids:
            calculate_stratified_background_paired_bootstrap_metrics(
                self.resnet_df,
                self.vit_df,
                iterations=7,
                seed=9,
                expected_classes=self.expected_classes,
            )

        self.assertEqual(draw_ids.call_count, 7)

    def test_missing_successful_class_raises_clear_error(self):
        only_class_a = self.resnet_df[
            self.resnet_df["Gerçek sınıf"] == "sınıf_a"
        ]
        with self.assertRaisesRegex(ValueError, "sınıf_b"):
            calculate_stratified_bootstrap_metrics(
                only_class_a,
                iterations=10,
                expected_classes=self.expected_classes,
            )


if __name__ == "__main__":
    unittest.main()
