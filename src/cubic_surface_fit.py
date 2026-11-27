import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.interpolate import griddata
from scipy.ndimage import gaussian_filter
from pathlib import Path

# =========================================
# 1. Load front-view facial landmarks
# =========================================

data = pd.read_csv(
    "results/multiview/front_landmarks.csv"
)

# Image dimensions
image_width = 606
image_height = 567

# Normalize image coordinates
x = data["x_pixel"].to_numpy() / image_width
y = data["y_pixel"].to_numpy() / image_height
z = data["z_relative"].to_numpy()

# Center coordinates
X_points = x - np.mean(x)
Y_points = np.mean(y) - y

# MediaPipe relative depth
Z_points = -z

# =========================================
# 2. Build computational grid
# =========================================

n = 100

x_grid = np.linspace(X_points.min(), X_points.max(), n)
y_grid = np.linspace(Y_points.min(), Y_points.max(), n)

X, Y = np.meshgrid(x_grid, y_grid)

# =========================================
# 3. Scattered data interpolation
# =========================================

Z_linear = griddata(
    (X_points, Y_points),
    Z_points,
    (X, Y),
    method="linear"
)

Z_nearest = griddata(
    (X_points, Y_points),
    Z_points,
    (X, Y),
    method="nearest"
)

Z = np.where(np.isnan(Z_linear), Z_nearest, Z_linear)

# =========================================
# 4. Natural cubic spline
# =========================================

def natural_spline(x_nodes, values, x_query):

    count = len(x_nodes)
    h = np.diff(x_nodes)

    A = np.zeros((count, count))
    b = np.zeros(count)

    A[0, 0] = 1
    A[-1, -1] = 1

    for i in range(1, count - 1):

        A[i, i - 1] = h[i - 1]
        A[i, i] = 2 * (h[i - 1] + h[i])
        A[i, i + 1] = h[i]

        b[i] = 6 * (
            (values[i + 1] - values[i]) / h[i]
            - (values[i] - values[i - 1]) / h[i - 1]
        )

    M = np.linalg.solve(A, b)

    result = np.zeros_like(x_query)

    for j, q in enumerate(x_query):

        i = np.searchsorted(x_nodes, q) - 1
        i = np.clip(i, 0, count - 2)

        hi = h[i]

        a = (x_nodes[i + 1] - q) / hi
        c = (q - x_nodes[i]) / hi

        result[j] = (
            a * values[i]
            + c * values[i + 1]
            + ((a**3 - a) * M[i]
               + (c**3 - c) * M[i + 1]) * hi**2 / 6
        )

    return result


# =========================================
# 5. Apply spline along both directions
# =========================================

Z_x = np.zeros_like(Z)

for j in range(n):
    Z_x[j, :] = natural_spline(
        x_grid,
        Z[j, :],
        x_grid
    )

Z_final = np.zeros_like(Z_x)

for i in range(n):
    Z_final[:, i] = natural_spline(
        y_grid,
        Z_x[:, i],
        y_grid
    )

# =========================================
# 6. Save numerical results
# =========================================

output_dir = Path("results/reconstruction")
output_dir.mkdir(parents=True, exist_ok=True)

np.savez(
    output_dir / "front_face_surface.npz",
    X=X,
    Y=Y,
    Z=Z_final
)

# =========================================
# 7. Visualization
# =========================================

fig = plt.figure(figsize=(12, 8))
ax = fig.add_subplot(111, projection="3d")

ax.plot_surface(
    X, Y, Z_final,
    cmap="viridis",
    edgecolor="none"
)

ax.scatter(
    X_points,
    Y_points,
    Z_points,
    color="red",
    s=5
)

ax.set_title("Front Facial Depth Surface")
ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_zlabel("Relative Depth")

plt.tight_layout()

fig.savefig(
    output_dir / "front_face_surface.png",
    dpi=200
)

plt.show()

print("Front facial surface generated.")
print("Grid:", Z_final.shape)
print("Landmarks:", len(X_points))




