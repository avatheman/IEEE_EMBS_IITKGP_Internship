# Lung segmentation report

## Scan information
- Scanner: SIEMENS Volume Zoom
- Modality: CT
- Convolution kernel: B30f
- Tube voltage (kVp): 120
- Number of slices: 150
- Volume shape (slices, rows, columns): (150, 512, 512)
- Pixel spacing (row x column): 0.543 x 0.543 mm
- Slice thickness (DICOM tag): 2.000 mm
- Measured gap between slices: 2.000 mm
- Voxel volume: 0.590 mm^3

## Lung volumes
Volume = voxel count x (PixelSpacing x PixelSpacing x slice gap).

| Structure | Volume (mL) |
|---|---|
| Right lung | 1807 |
| Left lung | 1510 |
| Total | 3317 |

## Components before clean-up
| Label | Volume (mL) | Centroid z/y/x (mm) | Touches top slice |
|---|---|---|---|
| 4 | 3242.4 | 163 / 151 / 129 | yes |
| 3 | 102.8 | 131 / 236 / 111 | yes |
| 1 | 75.4 | 33 / 87 / 189 | no |
| 2 | 23.5 | 125 / 205 / 259 | yes |

## Processing steps
1. Sorted slices by z-position and converted to Hounsfield Units.
2. Body mask, then air (< -400 HU) inside the body.
3. Trachea and main bronchi removed by slice-wise airway tracking.
4. Small components below the diaphragm (stomach/bowel gas) removed.
5. Right and left lung separated.
6. Vessels filled (2D hole filling per slice, then 3D closing, radius 2).

## 3D surface
![3D lung surface](3D_lung_surface.png)

Interactive version: `3D_lung_reconstruction.html`

## Segmentation check on CT slices
![Slices with lung outlines](lung_slices_check.png)
