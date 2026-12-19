import os
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
import pydicom
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from pydicom.multival import MultiValue
from scipy import ndimage as ndi
from skimage import measure, morphology
from skimage.segmentation import watershed

# =====================================================
# 0. CONFIGURATION (tune the pipeline from one place)
# =====================================================
# Keeping all thresholds and paths up front makes it easy
# to experiment with new scans without hunting through the script.

DICOM_FOLDER = "CT_Lung"        # Input folder containing axial .dcm files
OUTPUT_FOLDER = "output"        # Where figures, 3D meshes, and the report are saved
AUTO_OPEN_BROWSER = True        # Launch the interactive 3D HTML view automatically

# Attenuation cutoffs in Hounsfield Units (HU)
BODY_THRESHOLD_HU = -500        # Anything denser than this is treated as patient tissue
AIR_THRESHOLD_HU = -400         # Air-filled lung parenchyma sits well below this
MIN_OBJECT_VOXELS = 5000        # Ignore tiny isolated air specks (noise)

# Trachea tracking bounds
TRACHEA_MIN_AREA_MM2 = 20       # Too small to be an airway (likely noise)
TRACHEA_MAX_AREA_MM2 = 700      # Adult trachea is typically ~150–400 mm^2; higher means it merged into a lung
TRACHEA_DILATE_PX = 2           # Slight buffer so partial-volume airway walls are cleared too

# Component filtering and left/right splitting
LUNG_MIN_FRACTION = 0.10        # Keep regions at least 10% the size of the largest component
SPLIT_MAX_EROSIONS = 20         # Max 3D erosion steps if the lungs are still touching
SPLIT_MARKER_FRACTION = 0.20    # Require the smaller lung core to be at least 20% of the larger one

# Morphological cleanup for internal blood vessels
CLOSING_RADIUS = 2              # Small 3D ball radius (in voxels) to seal vessel gaps

# How to window the grayscale CT slices when plotting:
#   "header"     -> use WindowCenter / WindowWidth from DICOM metadata (falls back to percentile)
#   "percentile" -> stretch between the 1st and 99th intensity percentiles of each slice
#   "lung"       -> fixed lung window (center -600 HU, width 1500 HU)
DISPLAY_WINDOW = "header"
LUNG_WINDOW = (-1350, 150)      # (min HU, max HU)

os.makedirs(OUTPUT_FOLDER, exist_ok=True)


# =====================================================
# 1. LOAD & SORT DICOM SLICES
# =====================================================

if not os.path.isdir(DICOM_FOLDER):
    raise FileNotFoundError(
        f"Folder '{DICOM_FOLDER}' not found. Double-check your working directory."
    )

slices = []

for filename in os.listdir(DICOM_FOLDER):
    path = os.path.join(DICOM_FOLDER, filename)

    if not os.path.isfile(path):
        continue

    try:
        ds = pydicom.dcmread(path)

        # Only keep actual image slices that carry 3D spatial position and orientation
        if (
            hasattr(ds, "PixelData")
            and hasattr(ds, "ImagePositionPatient")
            and hasattr(ds, "ImageOrientationPatient")
        ):
            slices.append(ds)

    except Exception:
        # Silently skip non-DICOM files (e.g., READMEs, thumbnails)
        continue

if len(slices) < 2:
    raise ValueError("Not enough valid DICOM image slices found to build a 3D volume.")

# If a folder mixes scout views or different series, keep the most common matrix size
shape_counts = Counter((int(ds.Rows), int(ds.Columns)) for ds in slices)
main_shape = shape_counts.most_common(1)[0][0]
slices = [ds for ds in slices if (int(ds.Rows), int(ds.Columns)) == main_shape]

# Fail loudly if someone accidentally points this CT pipeline at an MRI or other modality
modality = str(getattr(slices[0], "Modality", "unknown"))
if modality != "CT":
    raise ValueError(
        f"Modality is '{modality}', not CT. HU conversion and HU thresholds "
        "do not apply. For MRI, display the images with the header "
        "WindowCenter/WindowWidth instead."
    )

# Sort slices from feet to head along the z-axis (so the last slice is the most superior)
slices.sort(key=lambda ds: float(ds.ImagePositionPatient[2]))

print("Number of slices:", len(slices))


# =====================================================
# 2. CONVERT RAW PIXELS TO HOUNSFIELD UNITS (HU)
# =====================================================
# Stored DICOM pixels are scaled integers. Rescaling puts them on the standard CT scale
# where air ~ -1000 HU, water ~ 0 HU, and dense bone > +300 HU.

hu_slices = []

for ds in slices:
    image = ds.pixel_array.astype(np.float32)

    slope = float(getattr(ds, "RescaleSlope", 1))
    intercept = float(getattr(ds, "RescaleIntercept", 0))

    hu_slices.append(image * slope + intercept)

hu_volume = np.stack(hu_slices)          # Shape: (slices, rows, columns)

print("3D CT volume shape:", hu_volume.shape)
print("HU range:", hu_volume.min(), hu_volume.max())


# =====================================================
# 3. READ VOXEL SPACING & SCANNER METADATA
# =====================================================
# Accurate volumes in mL require real physical dimensions:
#   - PixelSpacing gives row (y) and column (x) spacing in mm.
#   - The measured gap between consecutive ImagePositionPatient[2] values gives z spacing.
# (SliceThickness can differ from the true step size when slices overlap or skip gaps.)

first = slices[0]

row_spacing, col_spacing = map(float, first.PixelSpacing)   # mm (y, x)

positions = np.array([float(ds.ImagePositionPatient[2]) for ds in slices])
gaps = np.abs(np.diff(positions))
z_spacing = float(np.median(gaps))                          # mm (z)

if gaps.max() - gaps.min() > 0.01 * z_spacing:
    print(
        "WARNING: slice gaps are not uniform "
        f"(min {gaps.min():.3f} mm, max {gaps.max():.3f} mm). "
        "Volumes and the 3D surface are approximate."
    )

spacing = (z_spacing, row_spacing, col_spacing)             # (z, y, x) in mm
dz, dy, dx = spacing
voxel_volume_ml = dz * dy * dx / 1000.0                     # Convert mm^3 to mL

slice_thickness = float(getattr(first, "SliceThickness", np.nan))

print("Voxel spacing (z, y, x) in mm:", spacing)
print("Slice thickness tag (mm):", slice_thickness)
print("Voxel volume (mL):", voxel_volume_ml)

# We'll use this later to tell which side is the patient's left vs. right in DICOM LPS space
row_cosine_x = float(first.ImageOrientationPatient[0])


# =====================================================
# 4. BUILD A 2D-PER-SLICE BODY MASK
# =====================================================
# Before looking for air inside the lungs, we separate the patient from the surrounding room air.
# For each slice: threshold tissue, close small breaks in the skin border, fill enclosed cavities
# (so the air-filled lungs count as "inside the body"), and keep only the largest object.

inside_body_volume = np.zeros(hu_volume.shape, dtype=bool)

for i, hu_slice in enumerate(hu_volume):
    body = hu_slice > BODY_THRESHOLD_HU
    body = morphology.closing(body, morphology.disk(5))   # Patch tiny gaps along the skin edge
    body = ndi.binary_fill_holes(body)                    # Include lungs and airways inside the body

    labels = measure.label(body)
    if labels.max() == 0:
        continue

    counts = np.bincount(labels.ravel())
    counts[0] = 0                                         # Ignore background label 0

    inside_body_volume[i] = labels == np.argmax(counts)   # Keep only the torso (drops CT table/air)


# =====================================================
# 5. CREATE AN INITIAL LUNG CANDIDATE MASK
# =====================================================
# Everything that is both air-like (< -400 HU) and inside the body is a candidate.
# This naturally captures both lungs, the trachea, and sometimes stomach or bowel gas.

air_volume = hu_volume < AIR_THRESHOLD_HU
lung_candidate = air_volume & inside_body_volume

# Drop small isolated 3D air specks that can't be lungs or main airways
lung_candidate = morphology.remove_small_objects(
    lung_candidate, min_size=MIN_OBJECT_VOXELS, connectivity=3
)

occupancy = 100 * np.count_nonzero(lung_candidate) / lung_candidate.size
print("Voxels inside mask:", np.count_nonzero(lung_candidate))
print(f"Mask occupancy: {occupancy:.2f}%")


# =====================================================
# 6. AUDIT INITIAL 3D CONNECTED COMPONENTS
# =====================================================
# Printing a quick summary before cleanup helps confirm what's actually in the mask:
# usually one large blob (both lungs joined through the trachea) plus a few smaller pockets
# (stomach/bowel gas or edge artifacts).

labels_initial = measure.label(lung_candidate, connectivity=3)

if labels_initial.max() == 0:
    raise ValueError("No candidate regions found. Check HU calibration.")

regions_initial = sorted(
    measure.regionprops(labels_initial), key=lambda r: r.area, reverse=True
)

print(f"\n--- Initial components: {len(regions_initial)} ---")
print("label  volume mL   centroid z/y/x (mm)        z-range (mm)    touches top")

components_before = []          # Saved for the markdown report
for r in regions_initial[:8]:
    z0, _, _, z1, _, _ = r.bbox
    cz, cy, cx = r.centroid
    row = {
        "label": int(r.label),
        "volume_ml": r.area * voxel_volume_ml,
        "centroid_mm": (cz * dz, cy * dy, cx * dx),
        "touches_top": z1 == labels_initial.shape[0],
    }
    components_before.append(row)
    print(
        f"{row['label']:>5} {row['volume_ml']:>10.1f}   "
        f"({row['centroid_mm'][0]:6.1f},{row['centroid_mm'][1]:6.1f},"
        f"{row['centroid_mm'][2]:6.1f})   "
        f"({z0 * dz:6.1f},{z1 * dz:6.1f})   "
        f"{'yes' if row['touches_top'] else 'no'}"
    )


# =====================================================
# 7. TRACE & REMOVE THE TRACHEA
# =====================================================
# Because the trachea connects both lungs, simple thresholding merges them into one object.
# We locate the trachea near the top of the scan—where it shows up as a small, fairly round,
# centered air hole—then follow it downward slice by slice until it opens up into a lung.

pixel_area = dy * dx                                 # Area of one pixel in mm^2
min_px = TRACHEA_MIN_AREA_MM2 / pixel_area
max_px = TRACHEA_MAX_AREA_MM2 / pixel_area
n_slices, n_rows, n_cols = lung_candidate.shape

trachea_mask = np.zeros(lung_candidate.shape, dtype=bool)

# Step A: find a trachea seed in the uppermost slices (remember: last index = head end)
seed_slice = None
for i in range(n_slices - 1, -1, -1):
    lab = measure.label(lung_candidate[i], connectivity=1)
    for r in measure.regionprops(lab):
        _, cx = r.centroid
        is_small = min_px <= r.area <= max_px
        is_centred = abs(cx - n_cols / 2) < 0.25 * n_cols
        is_round = r.eccentricity < 0.8
        if is_small and is_centred and is_round:
            trachea_mask[i] = lab == r.label
            seed_slice = i
            break
    if seed_slice is not None:
        break

if seed_slice is None:
    print("WARNING: trachea seed not found; nothing removed in this step.")
else:
    # Step B: follow any overlapping airway downward, stopping once it merges with a lung
    last_slice = seed_slice
    for i in range(seed_slice - 1, -1, -1):
        lab = measure.label(lung_candidate[i], connectivity=1)
        areas = np.bincount(lab.ravel())

        overlap = np.unique(lab[trachea_mask[i + 1]])
        overlap = overlap[overlap > 0]
        if len(overlap) == 0:
            break                                    # Airway ended

        if any(areas[l] > max_px for l in overlap):
            break                                    # Reached the lung—stop before eating parenchyma

        trachea_mask[i] = np.isin(lab, overlap)
        last_slice = i

    # Slightly dilate in-plane only (no z-axis bleed) to remove partial-volume airway walls
    trachea_mask = ndi.binary_dilation(
        trachea_mask, structure=morphology.disk(TRACHEA_DILATE_PX)[None]
    )

    print(
        f"Trachea removed from slice {seed_slice} down to {last_slice} "
        f"(about {(seed_slice - last_slice + 1) * dz:.0f} mm long)"
    )

air_no_trachea = lung_candidate & ~trachea_mask


# =====================================================
# 8. DROP STOMACH / BOWEL GAS & SMALL OUTLIERS
# =====================================================
# Now that the airway is gone, abdominal gas pockets usually sit as smaller, separate blobs.
# A component is kept only if it is substantial compared to the largest component AND its
# vertical center falls inside that largest component's z-range.

labels_clean = measure.label(air_no_trachea, connectivity=3)

counts = np.bincount(labels_clean.ravel())
counts[0] = 0
if counts.max() == 0:
    raise ValueError("Mask became empty after trachea removal.")

regions_clean = sorted(
    measure.regionprops(labels_clean), key=lambda r: r.area, reverse=True
)

print(f"\n--- Components after trachea removal: {len(regions_clean)} ---")
print("label  volume mL   centroid z/y/x (mm)        z-range (mm)    touches top")
for r in regions_clean[:8]:
    z0, _, _, z1, _, _ = r.bbox
    cz, cy, cx = r.centroid
    print(
        f"{r.label:>5} {r.area * voxel_volume_ml:>10.1f}   "
        f"({cz * dz:6.1f},{cy * dy:6.1f},{cx * dx:6.1f})   "
        f"({z0 * dz:6.1f},{z1 * dz:6.1f})   "
        f"{'yes' if z1 == labels_clean.shape[0] else 'no'}"
    )

biggest = regions_clean[0]
big_z0, _, _, big_z1, _, _ = biggest.bbox

keep_labels = []
for r in regions_clean:
    large_enough = r.area >= LUNG_MIN_FRACTION * counts.max()
    z_inside = big_z0 <= r.centroid[0] <= big_z1
    if large_enough and z_inside:
        keep_labels.append(r.label)
    else:
        print(
            f"Dropped component {r.label}: {r.area * voxel_volume_ml:.1f} mL "
            "(too small / outside lung range -> likely stomach or bowel gas)"
        )

joined_lungs = np.isin(labels_clean, keep_labels)


# =====================================================
# 9. SEPARATE RIGHT & LEFT LUNGS
# =====================================================
# If trachea removal already separated the two lungs cleanly, we just grab them directly.
# If they still touch (for example across a thin anterior junction), we gently erode in 3D
# until two distinct lung cores appear, then grow them back inside the mask via watershed.

labels_join = measure.label(joined_lungs, connectivity=3)
counts = np.bincount(labels_join.ravel())
counts[0] = 0
order = np.argsort(counts)[::-1]                 # Labels sorted from largest to smallest

two_separate = (
    len(order) >= 2
    and counts[order[1]] > 0
    and counts[order[1]] >= SPLIT_MARKER_FRACTION * counts[order[0]]
)

if two_separate:
    print("\nLungs are already two separate components.")
    regions = np.zeros(joined_lungs.shape, np.uint8)
    regions[labels_join == order[0]] = 1
    regions[labels_join == order[1]] = 2

else:
    print("\nLungs are joined: splitting by erosion + watershed ...")
    box = ndi.find_objects(joined_lungs.astype(np.uint8))[0]   # Crop to bounding box for speed
    sub = joined_lungs[box]

    struct = ndi.generate_binary_structure(3, 1)               # 6-connected cross
    eroded = sub
    markers = None

    for k in range(1, SPLIT_MAX_EROSIONS + 1):
        eroded = ndi.binary_erosion(eroded, structure=struct)
        lab = measure.label(eroded, connectivity=1)
        c = np.bincount(lab.ravel())
        c[0] = 0
        o = np.argsort(c)[::-1]
        if len(o) >= 2 and c[o[1]] > 0 and c[o[1]] >= SPLIT_MARKER_FRACTION * c[o[0]]:
            markers = np.zeros(sub.shape, np.int32)
            markers[lab == o[0]] = 1
            markers[lab == o[1]] = 2
            print(f"Two lung cores found after {k} erosion(s).")
            break

    if markers is None:
        raise RuntimeError(
            "Could not separate left and right lung. Try increasing "
            "SPLIT_MAX_EROSIONS or inspecting the mask visually."
        )

    # Flooding on a flat zero image assigns every lung voxel to its nearest core
    sub_regions = watershed(np.zeros(sub.shape, np.uint8), markers, mask=sub)
    regions = np.zeros(joined_lungs.shape, np.uint8)
    regions[box] = sub_regions

# Use DICOM orientation (LPS: +x points to the patient's left) to label sides accurately
x1 = ndi.center_of_mass(regions == 1)[2]
x2 = ndi.center_of_mass(regions == 2)[2]
columns_toward_left = row_cosine_x > 0
label1_is_left = (x1 > x2) if columns_toward_left else (x1 < x2)

lung_labels = np.zeros(regions.shape, np.uint8)      # 1 = right lung, 2 = left lung
lung_labels[regions == 1] = 2 if label1_is_left else 1
lung_labels[regions == 2] = 1 if label1_is_left else 2


# =====================================================
# 10. FILL INTERNAL BLOOD VESSELS
# =====================================================
# Dense pulmonary vessels show up as dark holes inside the air-thresholded mask.
# We process each lung independently so morphological closing can't accidentally
# fuse the left and right lungs back together.

filled_lungs = {}

for lung_name, lung_id in (("Right lung", 1), ("Left lung", 2)):
    mask = lung_labels == lung_id

    # Step 1: fill interior holes on each 2D axial slice
    filled = np.zeros(mask.shape, dtype=bool)
    for i in range(mask.shape[0]):
        if mask[i].any():
            filled[i] = ndi.binary_fill_holes(mask[i])

    # Step 2: run a light 3D closing inside a padded bounding box (fast and memory-friendly)
    pad = CLOSING_RADIUS + 1
    box = ndi.find_objects(filled.astype(np.uint8))[0]
    box = tuple(slice(max(s.start - pad, 0), s.stop + pad) for s in box)

    closed = ndi.binary_closing(
        filled[box], structure=morphology.ball(CLOSING_RADIUS)
    )
    filled[box] |= closed               # Only fill gaps—never erase existing voxels

    filled_lungs[lung_name] = filled

right_lung = filled_lungs["Right lung"]
left_lung = filled_lungs["Left lung"]
lung_mask_3d = right_lung | left_lung


# =====================================================
# 11. COMPUTE LUNG VOLUMES (mL)
# =====================================================

right_ml = right_lung.sum() * voxel_volume_ml
left_ml = left_lung.sum() * voxel_volume_ml
total_ml = right_ml + left_ml

print(f"\nRight lung volume: {right_ml:.0f} mL")
print(f"Left lung volume:  {left_ml:.0f} mL")
print(f"Total lung volume: {total_ml:.0f} mL")


# =====================================================
# 12. BUILD & EXPORT THE 3D LUNG SURFACE
# =====================================================
# Marching cubes converts each binary 3D mask into a triangle mesh in physical mm.
# Padding by 1 voxel of zeros guarantees closed caps where a lung touches the scan border;
# subtracting `spacing` afterwards shifts the mesh right back to its true coordinates.

colours = {"Right lung": "royalblue", "Left lung": "tomato"}
masks = {"Right lung": right_lung, "Left lung": left_lung}

# --- 12a. Interactive HTML mesh (Plotly) ---
traces = []
for name, m in masks.items():
    padded = np.pad(m.astype(np.uint8), 1, mode="constant")
    verts, faces, _, _ = measure.marching_cubes(
        padded, level=0.5, spacing=spacing
    )
    verts -= np.array(spacing)

    traces.append(
        go.Mesh3d(
            x=verts[:, 2], y=verts[:, 1], z=verts[:, 0],   # Reorder (z, y, x) -> (x, y, z)
            i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
            color=colours[name], opacity=0.9, name=name,
            showlegend=True,
        )
    )

fig3d = go.Figure(data=traces)
fig3d.update_layout(
    title="3D Lung Reconstruction from CT",
    scene=dict(
        xaxis_title="X (mm)", yaxis_title="Y (mm)", zaxis_title="Z (mm)",
        aspectmode="data",              # Keep true anatomical proportions
    ),
    margin=dict(l=0, r=0, t=50, b=0),
)

html_file = os.path.join(OUTPUT_FOLDER, "3D_lung_reconstruction.html")
fig3d.write_html(html_file, auto_open=AUTO_OPEN_BROWSER)
print("Interactive 3D model saved to:", html_file)

# --- 12b. Static PNG preview for the report (Matplotlib) ---
# Using step_size=3 downsamples the mesh slightly so static rendering stays quick.
fig_static = plt.figure(figsize=(8, 8))
ax3d = fig_static.add_subplot(111, projection="3d")
all_verts = []

for name, m in masks.items():
    padded = np.pad(m.astype(np.uint8), 1, mode="constant")
    verts, faces, _, _ = measure.marching_cubes(
        padded, level=0.5, spacing=spacing, step_size=3
    )
    verts -= np.array(spacing)

    xyz = verts[:, [2, 1, 0]]
    poly = Poly3DCollection(
        xyz[faces], facecolor=colours[name], edgecolor="none", alpha=0.6
    )
    ax3d.add_collection3d(poly)
    all_verts.append(xyz)

all_verts = np.vstack(all_verts)
mins, maxs = all_verts.min(axis=0), all_verts.max(axis=0)
ax3d.set_xlim(mins[0], maxs[0])
ax3d.set_ylim(mins[1], maxs[1])
ax3d.set_zlim(mins[2], maxs[2])
ax3d.set_box_aspect(maxs - mins)
ax3d.set_xlabel("X (mm)")
ax3d.set_ylabel("Y (mm)")
ax3d.set_zlabel("Z (mm)")
ax3d.set_title("3D lung surface (blue = right, red = left)")
ax3d.view_init(elev=10, azim=-70)

png_3d = os.path.join(OUTPUT_FOLDER, "3D_lung_surface.png")
fig_static.savefig(png_3d, dpi=150, bbox_inches="tight")
plt.close(fig_static)
print("Static 3D picture saved to:", png_3d)


# =====================================================
# 13. SAVE 2D CONTOUR CHECKS ON CT SLICES
# =====================================================
# Automatically sample 25%, 50%, and 75% across the lungs' own z-span
# so the visual check always lands on informative slices regardless of scan length.

lung_z = np.nonzero(lung_mask_3d.any(axis=(1, 2)))[0]
slice_indices = np.linspace(lung_z.min(), lung_z.max(), 5)[1:-1].astype(int)

x_mm = (np.arange(n_cols) + 0.5) * col_spacing      # Pixel centers in mm
y_mm = (np.arange(n_rows) + 0.5) * row_spacing

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

for ax, idx in zip(axes, slice_indices):
    ds = slices[idx]
    if DISPLAY_WINDOW == "lung":
        vmin, vmax = LUNG_WINDOW
    elif (
        DISPLAY_WINDOW == "header"
        and hasattr(ds, "WindowCenter")
        and hasattr(ds, "WindowWidth")
    ):
        centre, width = ds.WindowCenter, ds.WindowWidth
        if isinstance(centre, (list, MultiValue)):   # Some scanners store multiple window presets
            centre = centre[0]
        if isinstance(width, (list, MultiValue)):
            width = width[0]
        vmin = float(centre) - float(width) / 2
        vmax = float(centre) + float(width) / 2
    else:
        vmin, vmax = np.percentile(hu_volume[idx], [1, 99])

    ax.imshow(
        hu_volume[idx],
        cmap="gray", vmin=vmin, vmax=vmax,
        extent=[0, n_cols * col_spacing, n_rows * row_spacing, 0],
    )

    # Overlay lung outlines: right = red, left = cyan
    for lung, colour in ((right_lung, "red"), (left_lung, "cyan")):
        if lung[idx].any():
            ax.contour(
                x_mm, y_mm, lung[idx].astype(float),
                levels=[0.5], colors=colour, linewidths=0.8,
            )

    ax.set_title(f"CT slice {idx}  (z = {positions[idx]:.1f} mm)")
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")

plt.tight_layout()
slices_png = os.path.join(OUTPUT_FOLDER, "lung_slices_check.png")
fig.savefig(slices_png, dpi=150)


# =====================================================
# 14. GENERATE A PRIVACY-SAFE MARKDOWN REPORT
# =====================================================
# Only technical acquisition parameters and derived metrics are logged—
# patient identifiers (name, ID, DOB) are intentionally excluded.

report_path = os.path.join(OUTPUT_FOLDER, "lung_report.md")
na = "not recorded"

with open(report_path, "w", encoding="utf-8") as f:
    f.write("# Lung segmentation report\n\n")

    f.write("## Scan information\n")
    f.write(f"- Scanner: {getattr(first, 'Manufacturer', na)} {getattr(first, 'ManufacturerModelName', '')}\n")
    f.write(f"- Modality: {modality}\n")
    f.write(f"- Convolution kernel: {getattr(first, 'ConvolutionKernel', na)}\n")
    f.write(f"- Tube voltage (kVp): {getattr(first, 'KVP', na)}\n")
    f.write(f"- Number of slices: {len(slices)}\n")
    f.write(f"- Volume shape (slices, rows, columns): {hu_volume.shape}\n")
    f.write(f"- Pixel spacing (row x column): {row_spacing:.3f} x {col_spacing:.3f} mm\n")
    f.write(f"- Slice thickness (DICOM tag): {slice_thickness:.3f} mm\n")
    f.write(f"- Measured gap between slices: {z_spacing:.3f} mm\n")
    f.write(f"- Voxel volume: {voxel_volume_ml * 1000:.3f} mm^3\n\n")

    f.write("## Lung volumes\n")
    f.write("Volume = voxel count x (PixelSpacing x PixelSpacing x slice gap).\n\n")
    f.write("| Structure | Volume (mL) |\n|---|---|\n")
    f.write(f"| Right lung | {right_ml:.0f} |\n")
    f.write(f"| Left lung | {left_ml:.0f} |\n")
    f.write(f"| Total | {total_ml:.0f} |\n\n")

    f.write("## Components before clean-up\n")
    f.write("| Label | Volume (mL) | Centroid z/y/x (mm) | Touches top slice |\n|---|---|---|---|\n")
    for row in components_before:
        c = row["centroid_mm"]
        f.write(
            f"| {row['label']} | {row['volume_ml']:.1f} | "
            f"{c[0]:.0f} / {c[1]:.0f} / {c[2]:.0f} | "
            f"{'yes' if row['touches_top'] else 'no'} |\n"
        )
    f.write("\n")

    f.write("## Processing steps\n")
    f.write("1. Sorted slices by z-position and converted to Hounsfield Units.\n")
    f.write(f"2. Body mask, then air (< {AIR_THRESHOLD_HU} HU) inside the body.\n")
    f.write("3. Trachea and main bronchi removed by slice-wise airway tracking.\n")
    f.write("4. Small components below the diaphragm (stomach/bowel gas) removed.\n")
    f.write("5. Right and left lung separated.\n")
    f.write(f"6. Vessels filled (2D hole filling per slice, then 3D closing, radius {CLOSING_RADIUS}).\n\n")

    f.write("## 3D surface\n")
    f.write(f"![3D lung surface]({os.path.basename(png_3d)})\n\n")
    f.write(f"Interactive version: `{os.path.basename(html_file)}`\n\n")

    f.write("## Segmentation check on CT slices\n")
    f.write(f"![Slices with lung outlines]({os.path.basename(slices_png)})\n")

print("Report saved to:", report_path)

plt.show()