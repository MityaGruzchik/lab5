"""
===============================================================================
Лабораторна робота No5 -- Технології Data Science
Тема: R&D пайплайн кластеризації та підрахунку об'єктів на зображенні

Автор:  [ПІБ студента]
Дата:   2026

Опис:
    Скрипт реалізує комплексний алгоритм, що поєднує метод машинного навчання
    (k-means кластеризація) з методами цифрової обробки зображень (OpenCV)
    для автоматичної сегментації та підрахунку об'єктів.
    Включає R&D етап вибору оптимального k, аналіз геометричних та кольорових
    ознак об'єктів, а також формування висновків.

Залежності:
    numpy, opencv-python, scikit-learn, matplotlib
===============================================================================
"""

import sys
from pathlib import Path
from typing import Tuple, Optional, List, Dict

import cv2
import numpy as np
from numpy.typing import NDArray
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt


class ObjectCounter:
    """
    Клас, що інкапсулює повний пайплайн обробки зображення:
    препроцесинг -> R&D аналіз -> кластеризація -> постобробка ->
    підрахунок -> аналіз ознак -> візуалізація -> висновки.
    """

    def __init__(
        self,
        n_clusters: int = 3,
        min_contour_area: int = 500,
        blur_kernel: Tuple[int, int] = (5, 5),
    ) -> None:
        self.n_clusters: int = n_clusters
        self.min_contour_area: int = min_contour_area
        self.blur_kernel: Tuple[int, int] = blur_kernel

        # Внутрішній стан пайплайну
        self._original: Optional[NDArray] = None
        self._preprocessed: Optional[NDArray] = None
        self._mask: Optional[NDArray] = None
        self._raw_mask: Optional[NDArray] = None
        self._contours: list = []
        self._count: int = 0
        self._object_features: List[Dict] = []
        self._silhouette_scores: Dict[int, float] = {}
        self._kmeans_model: Optional[KMeans] = None

    # -------------------------------------------------------------------
    #  ЕТАП 1: Завантаження та препроцесинг
    # -------------------------------------------------------------------

    def load_and_preprocess(self, image_path: str) -> NDArray:
        """
        Завантажує зображення, застосовує GaussianBlur та CLAHE
        для покращення якості.
        """
        print(">>> ЕТАП 1: Препроцесинг зображення...")

        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(f"[ПОМИЛКА] Файл не знайдено: {image_path}")

        image: NDArray = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"[ПОМИЛКА] Неможливо декодувати: {image_path}")

        self._original = image.copy()
        print(f"    Розмiр: {image.shape[1]}x{image.shape[0]} px, "
              f"каналiв: {image.shape[2]}")

        # Гауссове розмиття для зняття шумів
        blurred: NDArray = cv2.GaussianBlur(image, self.blur_kernel, sigmaX=0)
        print(f"    GaussianBlur (ядро {self.blur_kernel})")

        # CLAHE у просторі LAB для покращення контрасту
        lab: NDArray = cv2.cvtColor(blurred, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l_enhanced: NDArray = clahe.apply(l_ch)
        lab_enhanced: NDArray = cv2.merge([l_enhanced, a_ch, b_ch])
        enhanced: NDArray = cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)

        self._preprocessed = enhanced
        print("    CLAHE контраст завершено\n")
        return enhanced

    # -------------------------------------------------------------------
    #  ЕТАП 2: R&D -- вибір оптимального k (Silhouette Score)
    # -------------------------------------------------------------------

    def rd_select_optimal_k(
        self, image: NDArray, k_range: Tuple[int, int] = (2, 6)
    ) -> int:
        """
        R&D етап: перебір значень k та обчислення Silhouette Score
        для вибору оптимальної кількості кластерів.
        """
        print(">>> ЕТАП 2: R&D -- пошук оптимального k...")

        hsv: NDArray = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        h, w, c = hsv.shape
        pixels: NDArray = hsv.reshape(-1, c).astype(np.float32)

        # Субсемплінг для прискорення (не більше 50000 пікселів)
        max_samples: int = 50000
        if pixels.shape[0] > max_samples:
            rng = np.random.RandomState(42)
            idx = rng.choice(pixels.shape[0], max_samples, replace=False)
            sample = pixels[idx]
        else:
            sample = pixels

        best_k: int = k_range[0]
        best_score: float = -1.0

        for k in range(k_range[0], k_range[1] + 1):
            km = KMeans(n_clusters=k, init="k-means++", n_init=5,
                        max_iter=200, random_state=42)
            labels = km.fit_predict(sample)
            score = silhouette_score(sample, labels, sample_size=5000,
                                     random_state=42)
            self._silhouette_scores[k] = score
            marker = " <-- optimal" if score > best_score else ""
            print(f"    k={k}: Silhouette={score:.4f}{marker}")
            if score > best_score:
                best_score = score
                best_k = k

        self.n_clusters = best_k
        print(f"    Обрано k={best_k} (Silhouette={best_score:.4f})\n")
        return best_k

    # -------------------------------------------------------------------
    #  ЕТАП 3: ML-кластеризація (k-means)
    # -------------------------------------------------------------------

    def perform_kmeans_clustering(self, image: NDArray) -> NDArray:
        """
        K-means кластеризація у просторі HSV. Формує бінарну маску,
        де фон -- найбільший кластер, решта -- об'єкти.
        """
        print(">>> ЕТАП 3: ML-кластеризацiя (k-means)...")

        hsv: NDArray = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        h, w, c = hsv.shape
        pixels: NDArray = hsv.reshape(-1, c).astype(np.float32)

        km = KMeans(n_clusters=self.n_clusters, init="k-means++",
                    n_init=10, max_iter=300, random_state=42)
        labels: NDArray = km.fit_predict(pixels)
        self._kmeans_model = km
        print(f"    k={self.n_clusters}, iнерцiя={km.inertia_:.2f}")

        # Центроїди кластерів (HSV)
        for i, center in enumerate(km.cluster_centers_):
            print(f"    Центроїд {i}: H={center[0]:.1f} S={center[1]:.1f} "
                  f"V={center[2]:.1f}")

        cluster_map: NDArray = labels.reshape(h, w)

        # Фон -- найбільший кластер
        unique, counts = np.unique(labels, return_counts=True)
        bg_label: int = int(unique[np.argmax(counts)])
        print(f"    Фон: кластер {bg_label} ({counts[np.argmax(counts)]} px)")

        mask: NDArray = np.where(cluster_map != bg_label, 255, 0).astype(np.uint8)
        self._raw_mask = mask.copy()
        self._mask = mask
        print("    Маску сформовано\n")
        return mask

    # -------------------------------------------------------------------
    #  ЕТАП 4: Постобробка маски (морфологічні операції)
    # -------------------------------------------------------------------

    def postprocess_mask(self, mask: NDArray) -> NDArray:
        """
        Морфологічне очищення: ерозія, дилатація, closing, opening.
        """
        print(">>> ЕТАП 4: Постобробка маски...")

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        kernel_lg = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))

        result = cv2.erode(mask, kernel, iterations=2)
        result = cv2.dilate(result, kernel, iterations=2)
        result = cv2.morphologyEx(result, cv2.MORPH_CLOSE, kernel_lg, iterations=2)
        result = cv2.morphologyEx(result, cv2.MORPH_OPEN, kernel, iterations=1)

        self._mask = result
        print("    Ерозiя -> Дилатацiя -> Closing -> Opening\n")
        return result

    # -------------------------------------------------------------------
    #  ЕТАП 5: Пошук контурів та підрахунок
    # -------------------------------------------------------------------

    def find_and_count_objects(self, mask: NDArray) -> Tuple[list, int]:
        """
        cv2.findContours + фільтрація за площею.
        """
        print(">>> ЕТАП 5: Пошук контурiв та пiдрахунок...")

        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        print(f"    Контурiв (всього): {len(contours)}")

        valid: list = [c for c in contours if cv2.contourArea(c) >= self.min_contour_area]
        rejected = len(contours) - len(valid)

        self._contours = valid
        self._count = len(valid)

        print(f"    Мiн. площа: {self.min_contour_area} px^2")
        print(f"    Вiдкинуто: {rejected}")
        print(f"    >>> Знайдено об'єктiв: {self._count}\n")
        return valid, self._count

    # -------------------------------------------------------------------
    #  ЕТАП 6: Аналіз геометричних та кольорових ознак
    # -------------------------------------------------------------------

    def analyze_object_features(self) -> List[Dict]:
        """
        Для кожного знайденого об'єкта обчислює:
        - площу, периметр, circularity
        - bounding box
        - домінантний колір (середнє BGR в межах контуру)
        """
        print(">>> ЕТАП 6: Аналiз геометричних та кольорових ознак...")

        features: List[Dict] = []

        for idx, contour in enumerate(self._contours, start=1):
            area = cv2.contourArea(contour)
            perimeter = cv2.arcLength(contour, closed=True)
            # Circularity: 1.0 = ідеальне коло
            circularity = (4.0 * np.pi * area) / (perimeter ** 2) if perimeter > 0 else 0.0
            x, y, w, h = cv2.boundingRect(contour)

            # Домінантний колір: середнє значення пікселів всередині контуру
            obj_mask = np.zeros(self._original.shape[:2], dtype=np.uint8)
            cv2.drawContours(obj_mask, [contour], -1, 255, -1)
            mean_bgr = cv2.mean(self._original, mask=obj_mask)[:3]

            # Класифікація кольору за HSV
            hsv_pixel = cv2.cvtColor(
                np.uint8([[list(mean_bgr)]]), cv2.COLOR_BGR2HSV
            )[0][0]
            color_name = self._classify_color(hsv_pixel)

            feat = {
                "id": idx, "area": area, "perimeter": round(perimeter, 1),
                "circularity": round(circularity, 3),
                "bbox": (x, y, w, h),
                "mean_bgr": tuple(round(v, 1) for v in mean_bgr),
                "color": color_name,
            }
            features.append(feat)
            print(f"    Об'єкт {idx:2d}: площа={area:7.0f} px^2, "
                  f"P={perimeter:7.1f}, circ={circularity:.3f}, "
                  f"колiр={color_name}")

        self._object_features = features
        print(f"    Аналiз завершено для {len(features)} об'єктiв\n")
        return features

    @staticmethod
    def _classify_color(hsv: NDArray) -> str:
        """Класифікація кольору за діапазонами Hue у HSV."""
        h, s, v = int(hsv[0]), int(hsv[1]), int(hsv[2])
        if s < 40:
            return "бiлий" if v > 200 else ("сiрий" if v > 80 else "чорний")
        if h < 10 or h >= 165:
            return "червоний"
        if h < 25:
            return "помаранчевий"
        if h < 35:
            return "жовтий"
        if h < 85:
            return "зелений"
        if h < 130:
            return "синiй"
        return "фiолетовий"

    # -------------------------------------------------------------------
    #  ЕТАП 7: Візуалізація (розширений дашборд)
    # -------------------------------------------------------------------

    def visualize_results(self, save_path: Optional[str] = None) -> None:
        """
        Дашборд 2x3:
        [0,0] Оригінал  [0,1] Після препроцесингу  [0,2] Silhouette графік
        [1,0] Маска raw  [1,1] Маска clean          [1,2] Результат з контурами
        """
        print(">>> ЕТАП 7: Вiзуалiзацiя результатiв...")

        fig, axes = plt.subplots(2, 3, figsize=(18, 11))
        fig.suptitle("R&D Pipeline: K-Means Clustering & Object Counting",
                     fontsize=15, fontweight="bold")

        # [0,0] Оригінал
        axes[0, 0].imshow(cv2.cvtColor(self._original, cv2.COLOR_BGR2RGB))
        axes[0, 0].set_title("Оригiнальне зображення")
        axes[0, 0].axis("off")

        # [0,1] Після препроцесингу
        axes[0, 1].imshow(cv2.cvtColor(self._preprocessed, cv2.COLOR_BGR2RGB))
        axes[0, 1].set_title("Пiсля препроцесингу (Blur+CLAHE)")
        axes[0, 1].axis("off")

        # [0,2] Silhouette Score графік
        if self._silhouette_scores:
            ks = sorted(self._silhouette_scores.keys())
            scores = [self._silhouette_scores[k] for k in ks]
            axes[0, 2].bar(ks, scores, color="#4A90D9", edgecolor="black")
            axes[0, 2].bar([self.n_clusters],
                           [self._silhouette_scores[self.n_clusters]],
                           color="#E74C3C", edgecolor="black")
            axes[0, 2].set_xlabel("k (кiлькiсть кластерiв)")
            axes[0, 2].set_ylabel("Silhouette Score")
            axes[0, 2].set_title(f"R&D: оптимальне k={self.n_clusters}")
            axes[0, 2].set_xticks(ks)
        else:
            axes[0, 2].text(0.5, 0.5, "N/A", ha="center", va="center")
            axes[0, 2].axis("off")

        # [1,0] Маска до морфології
        if self._raw_mask is not None:
            axes[1, 0].imshow(self._raw_mask, cmap="gray")
            axes[1, 0].set_title("Маска (k-means, до морфологiї)")
        axes[1, 0].axis("off")

        # [1,1] Маска після морфології
        axes[1, 1].imshow(self._mask, cmap="gray")
        axes[1, 1].set_title("Маска (пiсля морфологiї)")
        axes[1, 1].axis("off")

        # [1,2] Результат з контурами
        annotated = self._original.copy()
        cv2.drawContours(annotated, self._contours, -1, (0, 255, 0), 2)
        for idx, cnt in enumerate(self._contours, 1):
            x, y, w, h = cv2.boundingRect(cnt)
            cv2.rectangle(annotated, (x, y), (x+w, y+h), (255, 0, 0), 2)
            cv2.putText(annotated, str(idx), (x, y-8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
        cv2.putText(annotated, f"Objects: {self._count}", (15, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
        axes[1, 2].imshow(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))
        axes[1, 2].set_title(f"Результат: {self._count} об'єктiв")
        axes[1, 2].axis("off")

        plt.tight_layout()
        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
            print(f"    Збережено: {save_path}")
        plt.show()
        print("    Вiзуалiзацiю завершено\n")

    # -------------------------------------------------------------------
    #  ЕТАП 8: Формування висновків
    # -------------------------------------------------------------------

    def generate_conclusions(self, save_path: Optional[str] = None) -> str:
        """
        Формує текстовий блок аналізу та висновків на основі
        отриманих результатів пайплайну.
        """
        print(">>> ЕТАП 8: Формування висновкiв та аналiзу...")

        # Статистика площ
        areas = [f["area"] for f in self._object_features]
        perimeters = [f["perimeter"] for f in self._object_features]
        circularities = [f["circularity"] for f in self._object_features]

        # Розподіл кольорів
        color_dist: Dict[str, int] = {}
        for f in self._object_features:
            color_dist[f["color"]] = color_dist.get(f["color"], 0) + 1

        # Silhouette info
        sil_info = ""
        if self._silhouette_scores:
            sil_lines = [f"      k={k}: {s:.4f}" for k, s in
                         sorted(self._silhouette_scores.items())]
            sil_info = "\n".join(sil_lines)

        text = f"""
{'='*65}
 АНАЛІЗ РЕЗУЛЬТАТІВ ТА ВИСНОВКИ
{'='*65}

1. ПАРАМЕТРИ ПАЙПЛАЙНУ
   - Метод кластеризації: k-means (scikit-learn)
   - Колірний простір: HSV
   - Кількість кластерів (k): {self.n_clusters}
   - Препроцесинг: GaussianBlur {self.blur_kernel} + CLAHE (LAB)
   - Постобробка: Erosion(2) -> Dilation(2) -> Closing(2) -> Opening(1)
   - Мін. площа контуру: {self.min_contour_area} px^2

2. R&D: ВИБІР ОПТИМАЛЬНОГО k (Silhouette Score)
{sil_info}
   Обґрунтування: обрано k={self.n_clusters}, оскільки воно демонструє
   найвищий Silhouette Score, що свідчить про найкращу сепарабельність
   кластерів при даній кількості груп.

3. РЕЗУЛЬТАТИ ПІДРАХУНКУ
   - Загальна кількість ідентифікованих об'єктів: {self._count}

4. ГЕОМЕТРИЧНІ ОЗНАКИ ОБ'ЄКТІВ
   - Площа (px^2):     min={min(areas):.0f}, max={max(areas):.0f}, avg={np.mean(areas):.0f}
   - Периметр (px):    min={min(perimeters):.1f}, max={max(perimeters):.1f}, avg={np.mean(perimeters):.1f}
   - Circularity:      min={min(circularities):.3f}, max={max(circularities):.3f}, avg={np.mean(circularities):.3f}
   (Circularity = 1.0 означає ідеальне коло)

5. КОЛЬОРОВИЙ РОЗПОДІЛ ОБ'ЄКТІВ
"""
        for color, cnt in sorted(color_dist.items(), key=lambda x: -x[1]):
            bar = "#" * cnt
            text += f"   {color:15s}: {cnt:3d}  {bar}\n"

        text += f"""
6. ВИСНОВКИ
   a) Алгоритм k-means успішно сегментував об'єкти від фону
      на основі кольорових ознак у просторі HSV.
   b) Етап R&D (перебір k з обчисленням Silhouette Score) дозволив
      автоматично визначити оптимальну кількість кластерів (k={self.n_clusters}).
   c) Морфологічні операції ефективно очистили маску від шумових
      артефактів та розривів контурів.
   d) Середня circularity={np.mean(circularities):.3f} підтверджує
      округлу форму більшості об'єктів на зображенні.
   e) Загалом ідентифіковано {self._count} об'єктів, що розподіляються
      за {len(color_dist)} кольоровими групами.
   f) Метод є робастним для зображень з контрастним фоном та
      може бути адаптований до інших задач сегментації.
{'='*65}
"""
        print(text)

        if save_path:
            Path(save_path).write_text(text, encoding="utf-8")
            print(f"    Висновки збережено: {save_path}")

        return text

    # -------------------------------------------------------------------
    #  Головний метод запуску повного пайплайну
    # -------------------------------------------------------------------

    def run(self, image_path: str, save_img: Optional[str] = None,
            save_conclusions: Optional[str] = None) -> int:
        """Послідовно виконує всі 8 етапів пайплайну."""
        print("=" * 65)
        print(" R&D PIPELINE: K-MEANS CLUSTERING & OBJECT COUNTING")
        print("=" * 65 + "\n")

        # Етап 1
        preprocessed = self.load_and_preprocess(image_path)
        # Етап 2: R&D
        self.rd_select_optimal_k(preprocessed, k_range=(2, 6))
        # Етап 3
        raw_mask = self.perform_kmeans_clustering(preprocessed)
        # Етап 4
        clean_mask = self.postprocess_mask(raw_mask)
        # Етап 5
        _, count = self.find_and_count_objects(clean_mask)
        # Етап 6
        self.analyze_object_features()
        # Етап 7
        self.visualize_results(save_path=save_img)
        # Етап 8
        self.generate_conclusions(save_path=save_conclusions)

        return count


# -----------------------------------------------------------------------
#  Точка входу
# -----------------------------------------------------------------------

def main() -> None:
    """Головна функція скрипта."""

    INPUT_IMAGE: str = "input_image.png"
    OUTPUT_IMAGE: str = "result.png"
    CONCLUSIONS_FILE: str = "conclusions.txt"
    MIN_CONTOUR_AREA: int = 500
    BLUR_KERNEL: Tuple[int, int] = (5, 5)

    counter = ObjectCounter(
        n_clusters=3,
        min_contour_area=MIN_CONTOUR_AREA,
        blur_kernel=BLUR_KERNEL,
    )

    try:
        counter.run(
            image_path=INPUT_IMAGE,
            save_img=OUTPUT_IMAGE,
            save_conclusions=CONCLUSIONS_FILE,
        )
    except (FileNotFoundError, ValueError) as error:
        print(f"\n[КРИТИЧНА ПОМИЛКА] {error}")
        sys.exit(1)


if __name__ == "__main__":
    main()
