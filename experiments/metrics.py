
import pandas as pd
import numpy as np


def calculate_model_metrics(results_df):
    if results_df.empty:
        return {}

    # Her görselin orijinal tahminini yalnızca bir kez say.
    original_df = results_df.drop_duplicates(
        subset=["Görsel ID"]
    )

    baseline_accuracy = (
        original_df["Orijinal tahmin doğru mu?"].mean() * 100
    )

    altered_accuracy = (
        results_df["Yeni tahmin doğru mu?"].mean() * 100
    )

    misclassification_rate = 100 - altered_accuracy

    instability_rate = (
        results_df["Tahmin değişti mi?"].mean() * 100
    )

    mean_true_class_confidence_drop = results_df[
        "Gerçek sınıf güven düşüşü (yüzde puan)"
    ].mean()

    return {
        "Baseline Accuracy (%)": round(baseline_accuracy, 2),
        "Altered Accuracy (%)": round(altered_accuracy, 2),
        "Misclassification Rate (%)": round(
            misclassification_rate, 2
        ),
        "Prediction Instability Rate (%)": round(
            instability_rate, 2
        ),
        "Mean True-class Confidence Drop (pp)": round(
            mean_true_class_confidence_drop, 2
        ),
        "Test sayısı": len(results_df),
        "Görsel sayısı": original_df["Görsel ID"].nunique(),
    }


def calculate_background_metrics(results_df):
    if results_df.empty:
        return pd.DataFrame()

    summary = results_df.groupby("Arka plan").agg(
        Test_Sayısı=("Görsel ID", "count"),
        Accuracy=("Yeni tahmin doğru mu?", "mean"),
        Instability=("Tahmin değişti mi?", "mean"),
        Confidence_Drop=(
            "Gerçek sınıf güven düşüşü (yüzde puan)",
            "mean",
        ),
    ).reset_index()

    summary["Accuracy (%)"] = (
        summary.pop("Accuracy") * 100
    ).round(2)

    summary["Instability (%)"] = (
        summary.pop("Instability") * 100
    ).round(2)

    summary["Ortalama güven düşüşü (pp)"] = (
        summary.pop("Confidence_Drop")
    ).round(2)

    return summary


def calculate_class_metrics(results_df):
    if results_df.empty:
        return pd.DataFrame()

    # Her görselin orijinal tahminini bir kez değerlendir.
    original_df = results_df.drop_duplicates(
        subset=["Görsel ID"]
    )

    baseline = (
        original_df.groupby("Gerçek sınıf")[
            "Orijinal tahmin doğru mu?"
        ]
        .mean()
        .mul(100)
        .rename("Baseline Accuracy (%)")
    )

    # Arka plan değişikliklerinden sonraki sonuçlar.
    summary = results_df.groupby("Gerçek sınıf").agg(
        Görsel_Sayısı=("Görsel ID", "nunique"),
        Accuracy=("Yeni tahmin doğru mu?", "mean"),
        Instability=("Tahmin değişti mi?", "mean"),
        Confidence_Drop=(
            "Gerçek sınıf güven düşüşü (yüzde puan)",
            "mean",
        ),
    )

    summary["Baseline Accuracy (%)"] = baseline
    summary["Accuracy (%)"] = summary.pop("Accuracy") * 100
    summary["Misclassification Rate (%)"] = (
        100 - summary["Accuracy (%)"]
    )
    summary["Instability (%)"] = summary.pop("Instability") * 100
    summary["Ortalama güven düşüşü (pp)"] = summary.pop(
        "Confidence_Drop"
    )

    summary = summary.round(2).reset_index()

    return summary


def calculate_bootstrap_metrics(results_df, iterations=2000, seed=42):
    if results_df.empty:
        return pd.DataFrame()

    rng = np.random.default_rng(seed)

    # Her görselin sonuçlarını birlikte tutuyoruz.
    image_groups = {
        image: group
        for image, group in results_df.groupby("Görsel ID")
    }

    image_ids = list(image_groups.keys())
    number_of_images = len(image_ids)

    if number_of_images < 2:
        return pd.DataFrame()

    baseline_accuracy = np.array([
        image_groups[image]["Orijinal tahmin doğru mu?"].iloc[0]
        for image in image_ids
    ], dtype=float)

    altered_accuracy = np.array([
        image_groups[image]["Yeni tahmin doğru mu?"].mean()
        for image in image_ids
    ])

    instability = np.array([
        image_groups[image]["Tahmin değişti mi?"].mean()
        for image in image_ids
    ])

    confidence_drop = np.array([
        image_groups[image][
            "Gerçek sınıf güven düşüşü (yüzde puan)"
        ].mean()
        for image in image_ids
    ])

    metrics = {
        "Baseline Accuracy (%)": baseline_accuracy * 100,
        "Altered Accuracy (%)": altered_accuracy * 100,
        "Prediction Instability (%)": instability * 100,
        "Mean True-class Confidence Drop (pp)": confidence_drop,
    }

    rows = []

    for metric_name, values in metrics.items():

        bootstrap_means = []

        for _ in range(iterations):
            sampled_indices = rng.integers(
                0,
                number_of_images,
                size=number_of_images,
            )

            sampled_values = values[sampled_indices]
            bootstrap_means.append(sampled_values.mean())

        lower_bound = np.percentile(bootstrap_means, 2.5)
        upper_bound = np.percentile(bootstrap_means, 97.5)

        rows.append({
            "Metrik": metric_name,
            "Ortalama": round(values.mean(), 2),
            "Alt %95 güven sınırı": round(lower_bound, 2),
            "Üst %95 güven sınırı": round(upper_bound, 2),
        })

    return pd.DataFrame(rows)


def calculate_paired_bootstrap_metrics(
    resnet_df,
    vit_df,
    iterations=2000,
    seed=42,
):
    if resnet_df.empty or vit_df.empty:
        return pd.DataFrame()

    resnet_groups = {
        image: group
        for image, group in resnet_df.groupby("Görsel ID")
    }

    vit_groups = {
        image: group
        for image, group in vit_df.groupby("Görsel ID")
    }

    common_images = sorted(
        set(resnet_groups.keys()) & set(vit_groups.keys())
    )

    if len(common_images) < 2:
        return pd.DataFrame()

    differences = {
        "Accuracy Difference (ResNet - ViT)": [],
        "Instability Difference (ResNet - ViT)": [],
        "Confidence Drop Difference (ResNet - ViT)": [],
    }

    for image in common_images:
        resnet_image = resnet_groups[image]
        vit_image = vit_groups[image]

        differences[
            "Accuracy Difference (ResNet - ViT)"
        ].append(
            (
                resnet_image["Yeni tahmin doğru mu?"].mean()
                - vit_image["Yeni tahmin doğru mu?"].mean()
            ) * 100
        )

        differences[
            "Instability Difference (ResNet - ViT)"
        ].append(
            (
                resnet_image["Tahmin değişti mi?"].mean()
                - vit_image["Tahmin değişti mi?"].mean()
            ) * 100
        )

        differences[
            "Confidence Drop Difference (ResNet - ViT)"
        ].append(
            resnet_image[
                "Gerçek sınıf güven düşüşü (yüzde puan)"
            ].mean()
            - vit_image[
                "Gerçek sınıf güven düşüşü (yüzde puan)"
            ].mean()
        )

    rng = np.random.default_rng(seed)
    rows = []
    number_of_images = len(common_images)

    for metric_name, values in differences.items():
        values = np.array(values)
        bootstrap_means = []

        for _ in range(iterations):
            sampled_indices = rng.integers(
                0,
                number_of_images,
                size=number_of_images,
            )

            bootstrap_means.append(
                values[sampled_indices].mean()
            )

        rows.append({
            "Metrik": metric_name,
            "Ortalama fark": round(values.mean(), 2),
            "Alt %95 güven sınırı": round(
                np.percentile(bootstrap_means, 2.5), 2
            ),
            "Üst %95 güven sınırı": round(
                np.percentile(bootstrap_means, 97.5), 2
            ),
        })

    return pd.DataFrame(rows)


def calculate_background_paired_bootstrap_metrics(
    resnet_df,
    vit_df,
    iterations=2000,
    seed=42,
):
    if resnet_df.empty or vit_df.empty:
        return pd.DataFrame()

    rng = np.random.default_rng(seed)

    common_backgrounds = sorted(
        set(resnet_df["Arka plan"])
        & set(vit_df["Arka plan"])
    )

    rows = []

    for background in common_backgrounds:

        resnet_background = resnet_df[
            resnet_df["Arka plan"] == background
        ]

        vit_background = vit_df[
            vit_df["Arka plan"] == background
        ]

        resnet_groups = {
            image: group
            for image, group in resnet_background.groupby("Görsel ID")
        }

        vit_groups = {
            image: group
            for image, group in vit_background.groupby("Görsel ID")
        }

        common_images = sorted(
            set(resnet_groups) & set(vit_groups)
        )

        number_of_images = len(common_images)

        if number_of_images < 2:
            continue

        differences = {
            "Accuracy Difference (ResNet - ViT)": [],
            "Instability Difference (ResNet - ViT)": [],
            "Confidence Drop Difference (ResNet - ViT)": [],
        }

        for image in common_images:

            resnet_image = resnet_groups[image]
            vit_image = vit_groups[image]

            differences[
                "Accuracy Difference (ResNet - ViT)"
            ].append(
                (
                    resnet_image["Yeni tahmin doğru mu?"].mean()
                    - vit_image["Yeni tahmin doğru mu?"].mean()
                ) * 100
            )

            differences[
                "Instability Difference (ResNet - ViT)"
            ].append(
                (
                    resnet_image["Tahmin değişti mi?"].mean()
                    - vit_image["Tahmin değişti mi?"].mean()
                ) * 100
            )

            differences[
                "Confidence Drop Difference (ResNet - ViT)"
            ].append(
                resnet_image[
                    "Gerçek sınıf güven düşüşü (yüzde puan)"
                ].mean()
                - vit_image[
                    "Gerçek sınıf güven düşüşü (yüzde puan)"
                ].mean()
            )

        for metric_name, values in differences.items():

            values = np.array(values)
            bootstrap_means = []

            for _ in range(iterations):

                sampled_indices = rng.integers(
                    0,
                    number_of_images,
                    size=number_of_images,
                )

                bootstrap_means.append(
                    values[sampled_indices].mean()
                )

            rows.append({
                "Arka plan": background,
                "Metrik": metric_name,
                "Görsel sayısı": number_of_images,
                "Ortalama fark": round(values.mean(), 2),
                "Alt %95 güven sınırı": round(
                    np.percentile(bootstrap_means, 2.5), 2
                ),
                "Üst %95 güven sınırı": round(
                    np.percentile(bootstrap_means, 97.5), 2
                ),
            })

    return pd.DataFrame(rows)


def calculate_class_paired_bootstrap_metrics(
    resnet_df,
    vit_df,
    iterations=2000,
    seed=42,
):
    if resnet_df.empty or vit_df.empty:
        return pd.DataFrame()

    rng = np.random.default_rng(seed)

    common_classes = sorted(
        set(resnet_df["Gerçek sınıf"])
        & set(vit_df["Gerçek sınıf"])
    )

    rows = []

    for class_name in common_classes:

        resnet_class = resnet_df[
            resnet_df["Gerçek sınıf"] == class_name
        ]

        vit_class = vit_df[
            vit_df["Gerçek sınıf"] == class_name
        ]

        resnet_groups = {
            image: group
            for image, group in resnet_class.groupby("Görsel ID")
        }

        vit_groups = {
            image: group
            for image, group in vit_class.groupby("Görsel ID")
        }

        common_images = sorted(
            set(resnet_groups) & set(vit_groups)
        )

        number_of_images = len(common_images)

        if number_of_images < 2:
            continue

        differences = {
            "Accuracy Difference (ResNet - ViT)": [],
            "Instability Difference (ResNet - ViT)": [],
            "Confidence Drop Difference (ResNet - ViT)": [],
        }

        for image in common_images:

            resnet_image = resnet_groups[image]
            vit_image = vit_groups[image]

            differences[
                "Accuracy Difference (ResNet - ViT)"
            ].append(
                (
                    resnet_image["Yeni tahmin doğru mu?"].mean()
                    - vit_image["Yeni tahmin doğru mu?"].mean()
                ) * 100
            )

            differences[
                "Instability Difference (ResNet - ViT)"
            ].append(
                (
                    resnet_image["Tahmin değişti mi?"].mean()
                    - vit_image["Tahmin değişti mi?"].mean()
                ) * 100
            )

            differences[
                "Confidence Drop Difference (ResNet - ViT)"
            ].append(
                resnet_image[
                    "Gerçek sınıf güven düşüşü (yüzde puan)"
                ].mean()
                - vit_image[
                    "Gerçek sınıf güven düşüşü (yüzde puan)"
                ].mean()
            )

        for metric_name, values in differences.items():

            values = np.array(values)
            bootstrap_means = []

            for _ in range(iterations):

                sampled_indices = rng.integers(
                    0,
                    number_of_images,
                    size=number_of_images,
                )

                bootstrap_means.append(
                    values[sampled_indices].mean()
                )

            rows.append({
                "Gerçek sınıf": class_name,
                "Metrik": metric_name,
                "Görsel sayısı": number_of_images,
                "Ortalama fark": round(values.mean(), 2),
                "Alt %95 güven sınırı": round(
                    np.percentile(bootstrap_means, 2.5), 2
                ),
                "Üst %95 güven sınırı": round(
                    np.percentile(bootstrap_means, 97.5), 2
                ),
            })

    return pd.DataFrame(rows)


def _validate_image_ids(results_df):
    if "Görsel ID" not in results_df.columns:
        raise ValueError("Sonuçlarda 'Görsel ID' sütunu bulunmalı.")

    image_ids = results_df["Görsel ID"]
    missing_image_ids = image_ids.isna() | (
        image_ids.astype("string").str.strip() == ""
    )
    if missing_image_ids.any():
        raise ValueError("Boş veya NaN Görsel ID değerleri bulunamaz.")


def _group_image_rows_by_class(results_df, expected_classes=None):
    if results_df.empty:
        raise ValueError("Sınıf tabakalı Bootstrap için başarılı sonuç yok.")

    _validate_image_ids(results_df)

    image_groups_by_class = {}

    for image_id, image_rows in results_df.groupby("Görsel ID", sort=True):
        classes = image_rows["Gerçek sınıf"].dropna().unique()

        if len(classes) != 1:
            raise ValueError(
                f"Görsel ID '{image_id}' tek bir gerçek sınıfa ait olmalı."
            )

        class_name = classes[0]
        image_groups_by_class.setdefault(class_name, {})[image_id] = image_rows

    observed_classes = set(image_groups_by_class)
    if expected_classes is None:
        expected_classes = sorted(observed_classes)
    else:
        expected_classes = sorted(set(expected_classes))

    unexpected_classes = observed_classes - set(expected_classes)
    if unexpected_classes:
        raise ValueError(
            "Beklenmeyen gerçek sınıflar bulundu: "
            + ", ".join(sorted(unexpected_classes))
        )

    missing_classes = set(expected_classes) - observed_classes
    if missing_classes:
        raise ValueError(
            "Başarılı görseli olmayan sınıflar: "
            + ", ".join(sorted(missing_classes))
        )

    return {
        class_name: image_groups_by_class[class_name]
        for class_name in expected_classes
    }


def _draw_stratified_image_ids(image_ids_by_class, rng):
    sampled_ids_by_class = {}

    for class_name, image_ids in image_ids_by_class.items():
        if not image_ids:
            raise ValueError(
                f"'{class_name}' sınıfında örneklenecek başarılı görsel yok."
            )

        sampled_indices = rng.integers(
            0,
            len(image_ids),
            size=len(image_ids),
        )
        sampled_ids_by_class[class_name] = [
            image_ids[index] for index in sampled_indices
        ]

    return sampled_ids_by_class


def _stratified_bootstrap_summary(
    metric_values_by_class,
    iterations,
    rng,
    estimate_column,
):
    class_names = list(next(iter(metric_values_by_class.values())))
    image_ids_by_class = {
        class_name: list(
            next(iter(metric_values_by_class.values()))[class_name]
        )
        for class_name in class_names
    }

    bootstrap_values = {
        metric_name: np.empty(iterations, dtype=float)
        for metric_name in metric_values_by_class
    }
    point_estimates = {
        metric_name: np.mean([
            value
            for class_name in class_names
            for value in values_by_class[class_name].values()
        ])
        for metric_name, values_by_class in metric_values_by_class.items()
    }

    for iteration in range(iterations):
        sampled_ids_by_class = _draw_stratified_image_ids(
            image_ids_by_class,
            rng,
        )

        for metric_name, values_by_class in metric_values_by_class.items():
            sampled_values = [
                values_by_class[class_name][image_id]
                for class_name, sampled_ids in sampled_ids_by_class.items()
                for image_id in sampled_ids
            ]
            bootstrap_values[metric_name][iteration] = np.mean(sampled_values)

    rows = []
    for metric_name, samples in bootstrap_values.items():
        rows.append({
            "Metrik": metric_name,
            estimate_column: round(point_estimates[metric_name], 2),
            "Alt %95 güven sınırı": round(
                np.percentile(samples, 2.5), 2
            ),
            "Üst %95 güven sınırı": round(
                np.percentile(samples, 97.5), 2
            ),
        })

    return pd.DataFrame(rows)


def _single_model_image_metric_values(image_groups_by_class):
    values = {
        "Baseline Accuracy (%)": {},
        "Altered Accuracy (%)": {},
        "Prediction Instability (%)": {},
        "Mean True-class Confidence Drop (pp)": {},
    }

    for class_name, image_groups in image_groups_by_class.items():
        for metric_name in values:
            values[metric_name][class_name] = {}

        for image_id, image_rows in image_groups.items():
            values["Baseline Accuracy (%)"][class_name][image_id] = (
                image_rows["Orijinal tahmin doğru mu?"].iloc[0] * 100
            )
            values["Altered Accuracy (%)"][class_name][image_id] = (
                image_rows["Yeni tahmin doğru mu?"].mean() * 100
            )
            values["Prediction Instability (%)"][class_name][image_id] = (
                image_rows["Tahmin değişti mi?"].mean() * 100
            )
            values[
                "Mean True-class Confidence Drop (pp)"
            ][class_name][image_id] = image_rows[
                "Gerçek sınıf güven düşüşü (yüzde puan)"
            ].mean()

    return values


def _paired_image_metric_differences(
    image_pairs_by_class,
    resnet_groups,
    vit_groups,
):
    differences = {
        "Accuracy Difference (ResNet - ViT)": {},
        "Instability Difference (ResNet - ViT)": {},
        "Confidence Drop Difference (ResNet - ViT)": {},
    }

    for class_name, image_ids in image_pairs_by_class.items():
        for metric_name in differences:
            differences[metric_name][class_name] = {}

        for image_id in image_ids:
            resnet_image = resnet_groups[class_name][image_id]
            vit_image = vit_groups[class_name][image_id]

            differences[
                "Accuracy Difference (ResNet - ViT)"
            ][class_name][image_id] = (
                resnet_image["Yeni tahmin doğru mu?"].mean()
                - vit_image["Yeni tahmin doğru mu?"].mean()
            ) * 100

            differences[
                "Instability Difference (ResNet - ViT)"
            ][class_name][image_id] = (
                resnet_image["Tahmin değişti mi?"].mean()
                - vit_image["Tahmin değişti mi?"].mean()
            ) * 100

            differences[
                "Confidence Drop Difference (ResNet - ViT)"
            ][class_name][image_id] = (
                resnet_image[
                    "Gerçek sınıf güven düşüşü (yüzde puan)"
                ].mean()
                - vit_image[
                    "Gerçek sınıf güven düşüşü (yüzde puan)"
                ].mean()
            )

    return differences


def _paired_image_groups_by_class(
    resnet_df,
    vit_df,
    expected_classes=None,
    background=None,
):
    if background is not None:
        resnet_df = resnet_df[resnet_df["Arka plan"] == background]
        vit_df = vit_df[vit_df["Arka plan"] == background]

    resnet_groups = _group_image_rows_by_class(resnet_df)
    vit_groups = _group_image_rows_by_class(vit_df)

    resnet_classes = set(resnet_groups)
    vit_classes = set(vit_groups)
    if expected_classes is None:
        expected_classes = sorted(resnet_classes & vit_classes)
    else:
        expected_classes = sorted(set(expected_classes))

    paired_ids_by_class = {}
    for class_name in expected_classes:
        resnet_ids = set(resnet_groups.get(class_name, {}))
        vit_ids = set(vit_groups.get(class_name, {}))
        common_ids = sorted(resnet_ids & vit_ids)

        if not common_ids:
            raise ValueError(
                f"'{class_name}' sınıfında iki model için ortak başarılı "
                "Görsel ID bulunamadı."
            )

        paired_ids_by_class[class_name] = common_ids

    resnet_paired_groups = {
        class_name: {
            image_id: resnet_groups[class_name][image_id]
            for image_id in image_ids
        }
        for class_name, image_ids in paired_ids_by_class.items()
    }
    vit_paired_groups = {
        class_name: {
            image_id: vit_groups[class_name][image_id]
            for image_id in image_ids
        }
        for class_name, image_ids in paired_ids_by_class.items()
    }

    return paired_ids_by_class, resnet_paired_groups, vit_paired_groups


def calculate_stratified_bootstrap_metrics(
    results_df,
    iterations=2000,
    seed=42,
    expected_classes=None,
):
    image_groups_by_class = _group_image_rows_by_class(
        results_df,
        expected_classes=expected_classes,
    )
    metric_values = _single_model_image_metric_values(image_groups_by_class)

    return _stratified_bootstrap_summary(
        metric_values,
        iterations,
        np.random.default_rng(seed),
        "Ortalama",
    )


def calculate_stratified_paired_bootstrap_metrics(
    resnet_df,
    vit_df,
    iterations=2000,
    seed=42,
    expected_classes=None,
):
    image_pairs_by_class, resnet_groups, vit_groups = (
        _paired_image_groups_by_class(
            resnet_df,
            vit_df,
            expected_classes=expected_classes,
        )
    )
    metric_values = _paired_image_metric_differences(
        image_pairs_by_class,
        resnet_groups,
        vit_groups,
    )

    return _stratified_bootstrap_summary(
        metric_values,
        iterations,
        np.random.default_rng(seed),
        "Ortalama fark",
    )


def calculate_stratified_background_paired_bootstrap_metrics(
    resnet_df,
    vit_df,
    iterations=2000,
    seed=42,
    expected_classes=None,
):
    if resnet_df.empty or vit_df.empty:
        raise ValueError(
            "Arka plan karşılaştırması için iki modelde de başarılı sonuç yok."
        )

    common_backgrounds = sorted(
        set(resnet_df["Arka plan"]) & set(vit_df["Arka plan"])
    )
    if not common_backgrounds:
        raise ValueError("İki model için ortak arka plan sonucu bulunamadı.")

    image_pairs_by_class, resnet_groups, vit_groups = (
        _paired_image_groups_by_class(
            resnet_df,
            vit_df,
            expected_classes=expected_classes,
        )
    )

    metric_values_by_background = {}
    for background in common_backgrounds:
        background_resnet_groups = {}
        background_vit_groups = {}

        for class_name, image_ids in image_pairs_by_class.items():
            background_resnet_groups[class_name] = {}
            background_vit_groups[class_name] = {}

            for image_id in image_ids:
                resnet_rows = resnet_groups[class_name][image_id]
                vit_rows = vit_groups[class_name][image_id]
                resnet_background_rows = resnet_rows[
                    resnet_rows["Arka plan"] == background
                ]
                vit_background_rows = vit_rows[
                    vit_rows["Arka plan"] == background
                ]

                if resnet_background_rows.empty or vit_background_rows.empty:
                    raise ValueError(
                        f"'{image_id}' için '{background}' arka planında "
                        "iki modelin de başarılı sonucu bulunmalı."
                    )

                background_resnet_groups[class_name][image_id] = (
                    resnet_background_rows
                )
                background_vit_groups[class_name][image_id] = (
                    vit_background_rows
                )

        metric_values_by_background[background] = (
            _paired_image_metric_differences(
                image_pairs_by_class,
                background_resnet_groups,
                background_vit_groups,
            )
        )

    rng = np.random.default_rng(seed)
    image_ids_by_class = {
        class_name: list(image_ids)
        for class_name, image_ids in image_pairs_by_class.items()
    }
    bootstrap_values = {
        (background, metric_name): np.empty(iterations, dtype=float)
        for background, metrics in metric_values_by_background.items()
        for metric_name in metrics
    }
    point_estimates = {
        (background, metric_name): np.mean([
            value
            for class_name in image_pairs_by_class
            for value in values_by_class[class_name].values()
        ])
        for background, metrics in metric_values_by_background.items()
        for metric_name, values_by_class in metrics.items()
    }

    for iteration in range(iterations):
        # Aynı ID örneklemi altı arka planın tamamında ortak kullanılır.
        sampled_ids_by_class = _draw_stratified_image_ids(
            image_ids_by_class,
            rng,
        )

        for background, metrics in metric_values_by_background.items():
            for metric_name, values_by_class in metrics.items():
                sampled_values = [
                    values_by_class[class_name][image_id]
                    for class_name, sampled_ids in sampled_ids_by_class.items()
                    for image_id in sampled_ids
                ]
                bootstrap_values[(background, metric_name)][iteration] = (
                    np.mean(sampled_values)
                )

    number_of_images = sum(
        len(image_ids)
        for image_ids in image_pairs_by_class.values()
    )

    rows = []
    for background in common_backgrounds:
        for metric_name in metric_values_by_background[background]:
            samples = bootstrap_values[(background, metric_name)]
            rows.append({
                "Arka plan": background,
                "Metrik": metric_name,
                "Görsel sayısı": number_of_images,
                "Ortalama fark": round(
                    point_estimates[(background, metric_name)], 2
                ),
                "Alt %95 güven sınırı": round(
                    np.percentile(samples, 2.5), 2
                ),
                "Üst %95 güven sınırı": round(
                    np.percentile(samples, 97.5), 2
                ),
            })

    return pd.DataFrame(rows)


def calculate_background_max_t_bootstrap_metrics(
    resnet_df,
    vit_df,
    iterations=2000,
    seed=42,
    expected_classes=None,
    expected_backgrounds=None,
):
    """Return MaxT simultaneous CIs for six backgrounds and three metrics."""
    if resnet_df.empty or vit_df.empty:
        raise ValueError(
            "MaxT analizi için iki modelde de başarılı sonuç bulunmalı."
        )
    if iterations < 2:
        raise ValueError("MaxT Bootstrap için en az iki tekrar gerekli.")

    for model_name, results_df in (
        ("ResNet-50", resnet_df),
        ("ViT-B/16", vit_df),
    ):
        if "Görsel ID" not in results_df.columns:
            raise ValueError(
                f"{model_name} sonuçlarında 'Görsel ID' sütunu bulunmalı."
            )

        image_ids = results_df["Görsel ID"]
        missing_image_ids = image_ids.isna() | (
            image_ids.astype("string").str.strip() == ""
        )
        if missing_image_ids.any():
            raise ValueError(
                f"{model_name} sonuçlarında boş/NaN Görsel ID bulunamaz."
            )

    common_backgrounds = set(resnet_df["Arka plan"]) & set(vit_df["Arka plan"])
    if expected_backgrounds is None:
        expected_backgrounds = sorted(common_backgrounds)
    else:
        expected_backgrounds = sorted(set(expected_backgrounds))

    if len(expected_backgrounds) != 6:
        raise ValueError(
            "MaxT ailesi için tam olarak altı arka plan rengi bekleniyor."
        )

    expected_background_set = set(expected_backgrounds)
    if (
        set(resnet_df["Arka plan"]) != expected_background_set
        or set(vit_df["Arka plan"]) != expected_background_set
    ):
        raise ValueError(
            "Her iki modelde de altı beklenen arka plan rengi bulunmalı; "
            "eksik veya beklenmeyen renk kaydı var."
        )

    if expected_classes is None:
        expected_classes = sorted(
            set(resnet_df["Gerçek sınıf"])
            | set(vit_df["Gerçek sınıf"])
        )
    else:
        expected_classes = sorted(set(expected_classes))

    resnet_groups = _group_image_rows_by_class(
        resnet_df,
        expected_classes=expected_classes,
    )
    vit_groups = _group_image_rows_by_class(
        vit_df,
        expected_classes=expected_classes,
    )

    resnet_ids = {
        image_id
        for image_groups in resnet_groups.values()
        for image_id in image_groups
    }
    vit_ids = {
        image_id
        for image_groups in vit_groups.values()
        for image_id in image_groups
    }
    if resnet_ids != vit_ids:
        resnet_only = sorted(resnet_ids - vit_ids)
        vit_only = sorted(vit_ids - resnet_ids)
        raise ValueError(
            "ResNet ve ViT Görsel ID kümeleri eşleşmiyor. "
            f"Yalnız ResNet: {resnet_only[:3]}; "
            f"yalnız ViT: {vit_only[:3]}."
        )

    image_pairs_by_class, resnet_groups, vit_groups = (
        _paired_image_groups_by_class(
            resnet_df,
            vit_df,
            expected_classes=expected_classes,
        )
    )

    for model_name, grouped_results in (
        ("ResNet-50", resnet_groups),
        ("ViT-B/16", vit_groups),
    ):
        for class_name, image_groups in grouped_results.items():
            for image_id, image_rows in image_groups.items():
                background_counts = image_rows["Arka plan"].value_counts()
                has_complete_backgrounds = (
                    len(image_rows) == len(expected_backgrounds)
                    and set(background_counts.index) == expected_background_set
                    and bool((background_counts == 1).all())
                )
                if not has_complete_backgrounds:
                    raise ValueError(
                        f"{model_name} için '{image_id}' ({class_name}) "
                        "görselinde altı arka planın her biri tam bir kez "
                        "bulunmalı."
                    )

    metric_names = [
        "Accuracy Difference (ResNet - ViT)",
        "Instability Difference (ResNet - ViT)",
        "Confidence Drop Difference (ResNet - ViT)",
    ]
    metric_values_by_background = {}

    for background in expected_backgrounds:
        background_resnet_groups = {
            class_name: {
                image_id: image_rows[
                    image_rows["Arka plan"] == background
                ]
                for image_id, image_rows in image_groups.items()
            }
            for class_name, image_groups in resnet_groups.items()
        }
        background_vit_groups = {
            class_name: {
                image_id: image_rows[
                    image_rows["Arka plan"] == background
                ]
                for image_id, image_rows in image_groups.items()
            }
            for class_name, image_groups in vit_groups.items()
        }
        metric_values_by_background[background] = (
            _paired_image_metric_differences(
                image_pairs_by_class,
                background_resnet_groups,
                background_vit_groups,
            )
        )

    comparisons = [
        (background, metric_name)
        for background in expected_backgrounds
        for metric_name in metric_names
    ]
    point_estimates = np.array([
        np.mean([
            value
            for class_name in image_pairs_by_class
            for value in metric_values_by_background[background][metric_name][
                class_name
            ].values()
        ])
        for background, metric_name in comparisons
    ], dtype=float)

    image_ids_by_class = {
        class_name: list(image_ids)
        for class_name, image_ids in image_pairs_by_class.items()
    }
    bootstrap_estimates = np.empty(
        (iterations, len(comparisons)),
        dtype=float,
    )
    rng = np.random.default_rng(seed)

    for iteration in range(iterations):
        sampled_ids_by_class = _draw_stratified_image_ids(
            image_ids_by_class,
            rng,
        )

        for column_index, (background, metric_name) in enumerate(comparisons):
            values_by_class = metric_values_by_background[background][metric_name]
            # Keep this as a list: repeated bootstrap ID draws retain their weight.
            sampled_values = [
                values_by_class[class_name][image_id]
                for class_name, sampled_ids in sampled_ids_by_class.items()
                for image_id in sampled_ids
            ]
            bootstrap_estimates[iteration, column_index] = np.mean(sampled_values)

    if not np.all(np.isfinite(bootstrap_estimates)):
        raise ValueError("MaxT Bootstrap tekrarlarında sonlu olmayan değer var.")

    standard_errors = np.std(bootstrap_estimates, axis=0, ddof=1)
    standardized_deviations = np.zeros_like(bootstrap_estimates)

    for column_index, standard_error in enumerate(standard_errors):
        if np.isclose(standard_error, 0.0, rtol=0.0, atol=1e-12):
            bootstrap_column = bootstrap_estimates[:, column_index]
            constant_distribution = np.allclose(
                bootstrap_column,
                bootstrap_column[0],
                rtol=0.0,
                atol=1e-12,
            )
            consistent_with_point = np.isclose(
                bootstrap_column[0],
                point_estimates[column_index],
                rtol=0.0,
                atol=1e-12,
            )
            if not constant_distribution or not consistent_with_point:
                background, metric_name = comparisons[column_index]
                raise ValueError(
                    "Standart hata sıfır olduğu halde Bootstrap dağılımı "
                    "nokta tahminiyle sabit ve tutarlı değil: "
                    f"{background} / {metric_name}."
                )
            continue

        standardized_deviations[:, column_index] = (
            bootstrap_estimates[:, column_index]
            - point_estimates[column_index]
        ) / standard_error

    max_t_statistics = np.max(np.abs(standardized_deviations), axis=1)
    critical_value = float(np.percentile(max_t_statistics, 95))
    number_of_images = sum(
        len(image_ids)
        for image_ids in image_pairs_by_class.values()
    )

    rows = []
    for column_index, (background, metric_name) in enumerate(comparisons):
        estimate = point_estimates[column_index]
        standard_error = standard_errors[column_index]
        rows.append({
            "Arka plan": background,
            "Metrik": metric_name,
            "Görsel sayısı": number_of_images,
            "Ortalama fark": round(estimate, 2),
            "Bootstrap SE": round(standard_error, 4),
            "MaxT kritik değeri (q95)": round(critical_value, 4),
            "Alt %95 eşzamanlı güven sınırı": round(
                estimate - critical_value * standard_error,
                2,
            ),
            "Üst %95 eşzamanlı güven sınırı": round(
                estimate + critical_value * standard_error,
                2,
            ),
        })

    return pd.DataFrame(rows)
