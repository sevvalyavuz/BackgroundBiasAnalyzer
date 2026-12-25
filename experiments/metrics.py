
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
