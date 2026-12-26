# T6 Theoretical Questions — Short Written Answers

Concise explanations for individual oral discussion covering the four from-scratch modules in `t6_from_scratch/`.

---

## 1. Why does NCC tolerate illumination changes better than SSD?
*(لماذا يتحمّل NCC تغيّر الإضاءة أكثر من SSD؟)*

Under a linear lighting change $I'(y,x) = a\,I(y,x) + b$ (gain/contrast $a > 0$, brightness offset $b$):
- **SSD** computes $\sum (I' - T)^2 = \sum (aI + b - T)^2$, which grows rapidly whenever $a \neq 1$ or $b \neq 0$, causing dark/bright non-matching patches to beat the true template.
- **Zero-mean NCC** (`TM_CCOEFF_NORMED`) subtracts each patch's local mean ($\bar{I}' = a\bar{I} + b$, so $b$ cancels identically) and divides by each patch's standard deviation ($\sqrt{\sum (a(I-\bar{I}))^2} = a\sqrt{\sum(I-\bar{I})^2}$, so $a$ cancels identically):
  $$\text{NCC}(I', T) = \text{NCC}(I, T)$$
Thus NCC depends purely on the *shape correlation* (cosine of the angle between zero-mean vectors), remaining invariant to affine brightness and contrast shifts.

---

## 2. Why is Hartley Coordinate Normalization required before DLT?
*(لماذا نحتاج Coordinate Normalization قبل خوارزمية DLT؟)*

Without normalization, pixel coordinates span $[0, 1280]$ while the homogeneous coordinate is $1$. In the DLT matrix $A$, columns containing $x'x$ reach magnitudes around $10^6$ while columns containing $-1$ stay at $1$. This extreme scale mismatch makes $A^T A$ poorly conditioned (condition number $\sim 10^{10}+$), amplifying floating-point and localization noise in the SVD solution.

**Hartley normalization** translates each point set's centroid to $(0, 0)$ and scales isotropically so the average distance from the origin is $\sqrt{2}$. All columns of $A$ then share comparable scale ($\sim O(1)$), sharply reducing the condition number and improving homography accuracy and invariance to coordinate units/origin shifts. Afterward, we denormalize via $H = T_{\text{dst}}^{-1} H_{\text{norm}} T_{\text{src}}$.

---

## 3. How does RANSAC reject outliers, and how is the iteration count determined?
*(كيف تتعامل RANSAC مع الـ Outliers؟)*

DLT minimizes squared algebraic error across *all* correspondences, so even a single gross outlier severely tilts the estimated homography. **RANSAC** instead repeatedly samples the minimal subset of **4 non-collinear correspondences**, fits a candidate $H$, counts how many total points fall within reprojection error $\tau$ (inliers), and keeps the largest consensus set — finally refitting DLT using **only** the inliers.

If the true inlier fraction is $w$, a single 4-point sample is outlier-free with probability $w^4$. To achieve confidence $p$ (e.g., $0.995$) of drawing at least one clean sample in $k$ iterations:
$$1 - (1 - w^4)^k \ge p \implies k \ge \frac{\log(1 - p)}{\log(1 - w^4)}$$
As better consensus sets are found, $w$ is updated to tighten $k$ adaptively.

---

## 4. Why use Inverse Warping with Bilinear Interpolation instead of Forward Warping?
*(لماذا نستعمل Inverse Warping مع Bilinear Interpolation؟)*

- **Forward warping** maps each integer source pixel $(x, y) \mapsto (x', y')$ in the destination, landing at non-integer positions and leaving **empty holes** (unwritten pixels) and overlapping collisions whenever regions stretch.
- **Inverse warping** iterates over *every* destination pixel $(x', y')$ (vectorized across a full `meshgrid` in NumPy), maps backward via $H^{-1}$ to fractional source coordinates $(x, y)$, and guarantees every output pixel is filled with zero holes.
- **Bilinear interpolation** blends the 4 surrounding source pixels proportionally to fractional offsets $(f_x, f_y)$, producing smooth anti-aliased letter strokes compared to the jagged aliasing of nearest-neighbor sampling.

---

## 5. What is the difference between Opening and Closing, and how does Two-Pass CCL handle U-shapes?
*(ما الفرق بين Opening وClosing، وكيف تعمل خوارزمية Connected Components Labeling؟)*

- **Opening** (`dilate(erode(I))`): removes small isolated foreground noise specks (smaller than the structuring element) and breaks thin spurious bridges while roughly preserving larger letter shapes.
- **Closing** (`erode(dilate(I))`): fills small interior pinholes and bridges tiny stroke gaps (such as faint ink breaks in a printed letter or frame border).
- **Two-Pass Connected Components Labeling (CCL)** with **Union-Find**:
  - *Pass 1 (raster scan):* Checks already-visited causal neighbors (left, top; plus top-left, top-right for 8-connectivity). If none are foreground, assigns a new label; if neighbors have different labels (e.g., the two arms of a `U` meeting at the bottom), assigns one and records their **equivalence** via `union()` with path compression.
  - *Pass 2:* Replaces every foreground pixel's provisional label with its canonical root label (`find()`), compacted to `1..K` so disconnected U/spiral arms share one exact label.

---

## 6. Why is the NumPy-only `matchTemplate` implemented via FFT + Prefix Sums?
Computing a naive sliding window over a `576×576` grid with a `32×32` template creates a `(545, 545, 32, 32)` tensor (~1.2 GB of RAM). Using the algebraic identity $\sum (I - \bar{I})(T - \bar{T}) = \sum I(T - \bar{T})$ lets us compute the numerator via 2D FFT cross-correlation in $O(HW \log(HW))$ and the local variance denominator via 2D integral images (prefix sums) in $O(HW)$, using minimal memory while matching `cv2.TM_CCOEFF_NORMED` to $\sim 10^{-5}$.
