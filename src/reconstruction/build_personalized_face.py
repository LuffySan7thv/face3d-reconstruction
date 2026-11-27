import numpy as np
import pandas as pd
import open3d as o3d

from pathlib import Path
from scipy.spatial import Delaunay

# =====================================
# 1. Load MediaPipe facial landmarks
# =====================================

data = pd.read_csv(
    "results/multiview/front_landmarks.csv"
)

points_2d = data[["x_pixel", "y_pixel"]].to_numpy()
depth = data["z_relative"].to_numpy()

image_width = 606 # width of front image

# =====================================
# 2. Construct 3D coordinates
# =====================================

X = (points_2d[:, 0] - points_2d[:, 0].mean()) / image_width
Y = -(points_2d[:, 1] - points_2d[:, 1].mean()) / image_width
Z = -depth

vertices = np.column_stack((X, Y, Z))

# =====================================
# 3. Delaunay triangulation
# =====================================

triangulation = Delaunay(
    points_2d
)

faces = triangulation.simplices

# Remove excessively long triangles
max_edge = 0.055

valid_faces = []

for face in faces:
    triangle = vertices[face]

    edges = [
        np.linalg.norm(triangle[0] - triangle[1]),
        np.linalg.norm(triangle[1] - triangle[2]),
        np.linalg.norm(triangle[2] - triangle[0])
    ]

    if max(edges) < max_edge:
        valid_faces.append(face)

faces = np.array(valid_faces)

# =====================================
# 4. Build 3D mesh
# =====================================

mesh = o3d.geometry.TriangleMesh()

mesh.vertices = o3d.utility.Vector3dVector(vertices)
mesh.triangles = o3d.utility.Vector3iVector(faces)

mesh.remove_degenerate_triangles()
mesh.remove_duplicated_triangles()
mesh.remove_unreferenced_vertices()
mesh.compute_vertex_normals()

# =====================================
# 5. Save mesh
# =====================================

output = Path("results/reconstruction")
output.mkdir(parents=True, exist_ok=True)

output_file = output / "personalized_face_mesh.ply"

o3d.io.write_triangle_mesh(
    str(output_file),
    mesh
)

print("Personalized face mesh saved!")
print("Vertices:", len(mesh.vertices))
print("Triangles:", len(mesh.triangles))

# =====================================
# 6. Improved visualization
# =====================================

mesh.compute_vertex_normals()

viewer = o3d.visualization.Visualizer()
viewer.create_window(
    window_name="3D Facial Reconstruction",
    width=1200,
    height=900
)

viewer.add_geometry(mesh)

render = viewer.get_render_option()
render.background_color = np.array([0.12, 0.14, 0.18])
render.mesh_show_back_face = True
render.mesh_show_wireframe = True
render.light_on = True

viewer.run()
viewer.destroy_window()








