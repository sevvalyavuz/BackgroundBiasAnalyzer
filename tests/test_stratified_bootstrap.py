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
    calculate_background_max_t_bootstrap_metrics,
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

        max_t = calculate_background_max_t_bootstrap_metrics(
            self.resnet_df,
            self.vit_df,
            iterations=100,
            seed=9,
            expected_classes=self.expected_classes,
            expected_backgrounds=BACKGROUNDS,
        )
        self.assertEqual(len(max_t), 18)
        self.assertTrue((max_t["Ortalama fark"] == 0).all())
        self.assertTrue((max_t["Bootstrap SE"] == 0).all())
        self.assertTrue((max_t["Alt %95 eşzamanlı güven sınırı"] == 0).all())
        self.assertTrue((max_t["Üst %95 eşzamanlı güven sınırı"] == 0).all())

    def test_max_t_estimates_match_stratified_pointwise_results(self):
        pointwise = calculate_stratified_background_paired_bootstrap_metrics(
            self.resnet_df,
            self.vit_df,
            iterations=100,
            seed=11,
            expected_classes=self.expected_classes,
        ).set_index(["Arka plan", "Metrik"])
        max_t = calculate_background_max_t_bootstrap_metrics(
            self.resnet_df,
            self.vit_df,
            iterations=100,
            seed=11,
            expected_classes=self.expected_classes,
            expected_backgrounds=BACKGROUNDS,
        ).set_index(["Arka plan", "Metrik"])

        pd.testing.assert_series_equal(
            pointwise["Ortalama fark"],
            max_t["Ortalama fark"],
            check_names=False,
        )

    def test_max_t_preserves_repeated_id_frequency_and_critical_value(self):
        vit_df = self.vit_df.copy()
        one_background = (
            (vit_df["Görsel ID"] == "sınıf_a/gorsel_0")
            & (vit_df["Arka plan"] == "Beyaz")
        )
        vit_df.loc[one_background, "Yeni tahmin doğru mu?"] = False
        vit_df.loc[one_background, "Tahmin değişti mi?"] = True
        all_rows_for_image = vit_df["Görsel ID"] == "sınıf_a/gorsel_0"
        vit_df.loc[
            all_rows_for_image,
            "Gerçek sınıf güven düşüşü (yüzde puan)",
        ] += 1

        repeated_first_draw = {
            "sınıf_a": [
                "sınıf_a/gorsel_0",
                "sınıf_a/gorsel_0",
                "sınıf_a/gorsel_0",
            ],
            "sınıf_b": [
                "sınıf_b/gorsel_0",
                "sınıf_b/gorsel_1",
                "sınıf_b/gorsel_2",
            ],
        }
        second_draw = {
            "sınıf_a": [
                "sınıf_a/gorsel_1",
                "sınıf_a/gorsel_2",
                "sınıf_a/gorsel_1",
            ],
            "sınıf_b": [
                "sınıf_b/gorsel_0",
                "sınıf_b/gorsel_1",
                "sınıf_b/gorsel_2",
            ],
        }
        with patch(
            "experiments.metrics._draw_stratified_image_ids",
            side_effect=[repeated_first_draw, second_draw],
        ):
            max_t = calculate_background_max_t_bootstrap_metrics(
                self.resnet_df,
                vit_df,
                iterations=2,
                seed=7,
                expected_classes=self.expected_classes,
                expected_backgrounds=BACKGROUNDS,
            )

        accuracy = max_t[
            (max_t["Arka plan"] == "Beyaz")
            & (max_t["Metrik"] == "Accuracy Difference (ResNet - ViT)")
        ].iloc[0]
        expected_se = np.std([50.0, 0.0], ddof=1)
        self.assertAlmostEqual(accuracy["Bootstrap SE"], expected_se, places=4)

        standardized_maxima = [
            max(
                abs(50 - 100 / 6) / expected_se,
                abs(-0.5 - (-1 / 6)) / np.std([-0.5, 0.0], ddof=1),
            ),
            max(
                abs(0 - 100 / 6) / expected_se,
                abs(0 - (-1 / 6)) / np.std([-0.5, 0.0], ddof=1),
            ),
        ]
        expected_critical_value = np.percentile(
            standardized_maxima,
            95,
        )
        self.assertAlmostEqual(
            accuracy["MaxT kritik değeri (q95)"],
            expected_critical_value,
            places=4,
        )

    def test_max_t_rejects_incomplete_id_background_records(self):
        incomplete_vit = self.vit_df.drop(
            self.vit_df[
                (self.vit_df["Görsel ID"] == "sınıf_a/gorsel_0")
                & (self.vit_df["Arka plan"] == "Gri")
            ].index
        )
        with self.assertRaisesRegex(ValueError, "altı arka plan"):
            calculate_background_max_t_bootstrap_metrics(
                self.resnet_df,
                incomplete_vit,
                iterations=20,
                expected_classes=self.expected_classes,
                expected_backgrounds=BACKGROUNDS,
            )

    def test_max_t_rejects_missing_or_nan_image_ids(self):
        missing_column = self.resnet_df.drop(columns=["Görsel ID"])
        nan_id_vit = self.vit_df.copy()
        nan_id_vit.loc[nan_id_vit.index[0], "Görsel ID"] = np.nan
        blank_id_resnet = self.resnet_df.copy()
        blank_id_resnet.loc[blank_id_resnet.index[0], "Görsel ID"] = "  "

        invalid_inputs = [
            (missing_column, self.vit_df),
            (self.resnet_df, nan_id_vit),
            (blank_id_resnet, self.vit_df),
        ]
        for resnet_df, vit_df in invalid_inputs:
            with self.subTest(
                resnet_id_column="Görsel ID" in resnet_df.columns,
                vit_contains_nan=vit_df["Görsel ID"].isna().any(),
            ):
                with self.assertRaisesRegex(ValueError, "Görsel ID"):
                    calculate_background_max_t_bootstrap_metrics(
                        resnet_df,
                        vit_df,
                        iterations=20,
                        expected_classes=self.expected_classes,
                        expected_backgrounds=BACKGROUNDS,
                    )

    def test_max_t_rejects_mismatched_model_image_id_sets(self):
        one_id = "sınıf_a/gorsel_0"
        mismatched_vit = self.vit_df[
            self.vit_df["Görsel ID"] != one_id
        ]

        with self.assertRaisesRegex(ValueError, "ID kümeleri eşleşmiyor"):
            calculate_background_max_t_bootstrap_metrics(
                self.resnet_df,
                mismatched_vit,
                iterations=20,
                expected_classes=self.expected_classes,
                expected_backgrounds=BACKGROUNDS,
            )

    def test_max_t_rejects_duplicate_background_record_for_an_image(self):
        duplicated_row = self.resnet_df[
            (self.resnet_df["Görsel ID"] == "sınıf_a/gorsel_0")
            & (self.resnet_df["Arka plan"] == "Beyaz")
        ]
        duplicated_resnet = pd.concat(
            [self.resnet_df, duplicated_row],
            ignore_index=True,
        )

        with self.assertRaisesRegex(ValueError, "altı arka planın her biri"):
            calculate_background_max_t_bootstrap_metrics(
                duplicated_resnet,
                self.vit_df,
                iterations=20,
                expected_classes=self.expected_classes,
                expected_backgrounds=BACKGROUNDS,
            )

    def test_max_t_rejects_missing_expected_class(self):
        with self.assertRaisesRegex(ValueError, "sınıf_c"):
            calculate_background_max_t_bootstrap_metrics(
                self.resnet_df,
                self.vit_df,
                iterations=20,
                expected_classes=self.expected_classes + ["sınıf_c"],
                expected_backgrounds=BACKGROUNDS,
            )

    def test_max_t_rejects_zero_se_inconsistent_with_point_estimate(self):
        vit_df = self.vit_df.copy()
        changed_row = (
            (vit_df["Görsel ID"] == "sınıf_a/gorsel_0")
            & (vit_df["Arka plan"] == "Beyaz")
        )
        vit_df.loc[changed_row, "Yeni tahmin doğru mu?"] = False

        repeated_draw = {
            "sınıf_a": ["sınıf_a/gorsel_0"] * 3,
            "sınıf_b": ["sınıf_b/gorsel_0"] * 3,
        }
        with patch(
            "experiments.metrics._draw_stratified_image_ids",
            side_effect=[repeated_draw, repeated_draw],
        ):
            with self.assertRaisesRegex(
                ValueError,
                "Standart hata sıfır olduğu halde",
            ):
                calculate_background_max_t_bootstrap_metrics(
                    self.resnet_df,
                    vit_df,
                    iterations=2,
                    seed=13,
                    expected_classes=self.expected_classes,
                    expected_backgrounds=BACKGROUNDS,
                )

    def test_max_t_seed_is_reproducible(self):
        first = calculate_background_max_t_bootstrap_metrics(
            self.resnet_df,
            self.vit_df,
            iterations=100,
            seed=67,
            expected_classes=self.expected_classes,
            expected_backgrounds=BACKGROUNDS,
        )
        second = calculate_background_max_t_bootstrap_metrics(
            self.resnet_df,
            self.vit_df,
            iterations=100,
            seed=67,
            expected_classes=self.expected_classes,
            expected_backgrounds=BACKGROUNDS,
        )
        pd.testing.assert_frame_equal(first, second)

    def test_max_t_uses_one_shared_stratified_draw_per_iteration(self):
        with patch(
            "experiments.metrics._draw_stratified_image_ids",
            wraps=_draw_stratified_image_ids,
        ) as draw_ids:
            calculate_background_max_t_bootstrap_metrics(
                self.resnet_df,
                self.vit_df,
                iterations=7,
                seed=9,
                expected_classes=self.expected_classes,
                expected_backgrounds=BACKGROUNDS,
            )

        self.assertEqual(draw_ids.call_count, 7)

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

    def test_all_stratified_entries_reject_missing_image_ids(self):
        stratified_entries = (
            calculate_stratified_bootstrap_metrics,
            calculate_stratified_paired_bootstrap_metrics,
            calculate_stratified_background_paired_bootstrap_metrics,
        )
        invalid_ids = (np.nan, None, "", "   ")

        for entry_point in stratified_entries:
            for invalid_id in invalid_ids:
                invalid_resnet = self.resnet_df.copy()
                invalid_resnet.loc[
                    invalid_resnet.index[0], "Görsel ID"
                ] = invalid_id

                with self.subTest(
                    entry=entry_point.__name__,
                    model="ResNet-50",
                    invalid_id=repr(invalid_id),
                ):
                    with self.assertRaisesRegex(ValueError, "Görsel ID"):
                        if entry_point is calculate_stratified_bootstrap_metrics:
                            entry_point(
                                invalid_resnet,
                                iterations=20,
                                expected_classes=self.expected_classes,
                            )
                        else:
                            entry_point(
                                invalid_resnet,
                                self.vit_df,
                                iterations=20,
                                expected_classes=self.expected_classes,
                            )

                if entry_point is calculate_stratified_bootstrap_metrics:
                    continue

                invalid_vit = self.vit_df.copy()
                invalid_vit.loc[invalid_vit.index[0], "Görsel ID"] = invalid_id
                with self.subTest(
                    entry=entry_point.__name__,
                    model="ViT-B/16",
                    invalid_id=repr(invalid_id),
                ):
                    with self.assertRaisesRegex(ValueError, "Görsel ID"):
                        entry_point(
                            self.resnet_df,
                            invalid_vit,
                            iterations=20,
                            expected_classes=self.expected_classes,
                        )

    def test_all_stratified_entries_reject_missing_image_id_column(self):
        missing_id_column = self.resnet_df.drop(columns=["Görsel ID"])

        with self.assertRaisesRegex(ValueError, "Görsel ID"):
            calculate_stratified_bootstrap_metrics(
                missing_id_column,
                iterations=20,
                expected_classes=self.expected_classes,
            )

        for entry_point in (
            calculate_stratified_paired_bootstrap_metrics,
            calculate_stratified_background_paired_bootstrap_metrics,
        ):
            with self.subTest(entry=entry_point.__name__):
                with self.assertRaisesRegex(ValueError, "Görsel ID"):
                    entry_point(
                        missing_id_column,
                        self.vit_df,
                        iterations=20,
                        expected_classes=self.expected_classes,
                    )

                missing_vit_id_column = self.vit_df.drop(columns=["Görsel ID"])
                with self.assertRaisesRegex(ValueError, "Görsel ID"):
                    entry_point(
                        self.resnet_df,
                        missing_vit_id_column,
                        iterations=20,
                        expected_classes=self.expected_classes,
                    )


if __name__ == "__main__":
    unittest.main()
