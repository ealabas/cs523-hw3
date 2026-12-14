#!/usr/bin/env python
# coding: utf-8

# ## CS523 Homework 3
# 
# Emirhan Alabaş S028490 emirhan.alabas@ozu.edu.tr
# 
# ## Introduction
# 
# This report focuses on feature matching, homography estimation and optical flow. In Problem 1 three feature pipelines are compared on a pair of graffiti images and a homography is estimated to align them. In Problem 2 Lucas–Kanade and Horn–Schunck optical flow methods are applied to two frames from the RubberWhale sequence. The estimated flow is evaluated against the ground truth and used to reconstruct frame 10 from frame 11. The implementation is also avaliable in the GitHub repository: https://github.com/ealabas/cs523-hw3

# ## Problem 1

# For the first problem 2 image of the same scene are used. Images are shown below.

# In[2]:


from pathlib import Path

import cv2
import matplotlib.pyplot as plt

# image paths
input_dir = Path("input")
image_paths = [input_dir / "img1.ppm", input_dir / "img2.ppm"]
images = []

# read the images
for path in image_paths:
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(f"Could not load {path.resolve()}")
    images.append(image)

img1, img2 = images

# display the images
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, image, path in zip(axes, images, image_paths):
    ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    ax.set_title(path.name)
    ax.axis("off")

plt.tight_layout()
plt.show()


# Both images are converted to grayscale before feature extraction. SIFT finds 2,674 keypoints in the first image and 3,062 in the second image. Each SIFT descriptor has 128 components.

# In[3]:


img1_gray = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
img2_gray = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

sift = cv2.SIFT_create()
keypoints1, descriptors1 = sift.detectAndCompute(img1_gray, None)
keypoints2, descriptors2 = sift.detectAndCompute(img2_gray, None)

print(f"img1: {len(keypoints1)} keypoints, descriptors {descriptors1.shape}")
print(f"img2: {len(keypoints2)} keypoints, descriptors {descriptors2.shape}")


# For each descriptor in the first image two nearest descriptors in the second image are found using L2 distance. Lowe's ratio test keeps a match when the closest distance is less than 0.75 times the second closest distance. This removes matches for similar distances. A total of 1,099 SIFT matches pass the test and are drawn below.

# In[4]:


METHOD = "SIFT"
ratio_threshold = 0.75

# using L2 distance
norm = cv2.NORM_L2 if METHOD == "SIFT" else cv2.NORM_HAMMING
bf = cv2.BFMatcher(norm, crossCheck=False)
# find two nearest descriptors
matching = bf.knnMatch(descriptors1, descriptors2, k=2)

# finding the best matches with threshold
bestMatches = []
for neighbors in matching:
    if len(neighbors) == 2:
        nearest, second_nearest = neighbors
        # keep the closer match
        if nearest.distance < ratio_threshold * second_nearest.distance:
            bestMatches.append(nearest)

print(f"k-NN match groups: {len(matching)}")
print(f"Matches after Lowe's ratio test: {len(bestMatches)}")

# drawing matches between two images
best_match_img = cv2.drawMatches(
    img1, keypoints1,
    img2, keypoints2,
    bestMatches, None,
    flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
)

cv2.imwrite(f"output/{METHOD}_Matches.png", best_match_img)

plt.figure(figsize=(16, 8))
plt.imshow(cv2.cvtColor(best_match_img, cv2.COLOR_BGR2RGB))
plt.title(f"{METHOD} matches after Lowe's ratio test")
plt.axis("off")
plt.show()


# The ground-truth homography in `H1to2p` maps each matched point from the first image to the second image. The projected point is compared with the matched keypoint using Euclidean distance. A match is correct when Euclidean distance is below 4 pixels.
# 
# $$
# \text{Repeatability} = \frac{N_{\mathrm{correct}}}{(N_1+N_2)/2}
# $$
# 
# For SIFT 1030 of the 1099 filtered matches satisfy the distance threshold. The average keypoint count is 2868. Repeatability calculated as 35.91%.

# In[5]:


import numpy as np

# ground-truth
H_gt = np.loadtxt(input_dir / "H1to2p")
# selecting threshold
pixel_threshold = 4.0
correct_matches = 0

for match in bestMatches:
    # selecting 2 pairs
    x1, y1 = keypoints1[match.queryIdx].pt
    x2, y2 = keypoints2[match.trainIdx].pt

    projected = H_gt @ np.array([x1, y1, 1.0])
    if np.isclose(projected[2], 0.0):
        continue
    # calculating error
    predicted_xy = projected[:2] / projected[2]
    error = np.linalg.norm(predicted_xy - np.array([x2, y2]))

    # matches satisfy the threshold are correct matches
    if error < pixel_threshold:
        correct_matches += 1

average_keypoints = (len(keypoints1) + len(keypoints2)) / 2
# calculating repeatability
repeatability = correct_matches / average_keypoints

print(f"Pixel threshold: {pixel_threshold:.1f} px")
print(f"Correct matches: {correct_matches} / {len(bestMatches)}")
print(f"Average keypoint count: {average_keypoints:.1f}")
print(f"Repeatability: {repeatability:.2%}")


# ### Comparison of Feature Pipelines
# 
# A pipeline is created for comparing different methods. The same ratio threshold of 0.75 and geometric threshold of 4 pixels are used for all three pipelines. SIFT uses L2 distance. ORB and MSDDetector with ORB descriptors use Hamming distance because their descriptors are binary.
# 
# | Pipeline | Keypoints in image 1 | Keypoints in image 2 | Filtered matches | Correct matches | Repeatability |
# |---|---:|---:|---:|---:|---:|
# | SIFT | 2,674 | 3,062 | 1,099 | 1,030 | 35.91% |
# | ORB | 500 | 500 | 199 | 192 | 38.40% |
# | MSDDetector + ORB | 1,760 | 1,999 | 37 | 24 | 1.28% |
# 
# SIFT provides the most amount of accurate matches and matches of SIFT span a larger area of the picture. Although the match figure of SIFT appears crowded due to the numerous lines are drawn SIFT provides more correspondences across the image. Although ORB identifies fewer keypoints and fewer right matches has a higher percentage of keypoint count of ORB contributes to correct matches. In contrast to SIFT, which divides 1030 by 2868, 192 right matches are separated by an average of 500 keypoints. This explains why ORB's repeatability on this pair of images is higher.
# 
# While many keypoints are found by MSDDetector using ORB descriptors, only 37 matches pass the ratio test. The nearest match is not close enough to the second-nearest match at the selected threshold for most of query descriptors. Just 24 of the 37 matches that were kept corresponded with the ground-truth estimate. The low repeatability of this pipeline is caused by both the geometric flaws and the minimal number of retained matches.

# In[6]:


import numpy as np

# ground-truth
H_gt = np.loadtxt(input_dir / "H1to2p")
ratio_threshold = 0.75
pixel_threshold = 4.0

output_dir = Path("output")
output_dir.mkdir(exist_ok=True)

sift_features = (keypoints1, descriptors1, keypoints2, descriptors2)
pipeline_results = {}

# finding best matches for each method
for method in ("SIFT", "ORB", "MSDDetector"):
    # SIFT using L2 distance
    if method == "SIFT":
        kp1, desc1, kp2, desc2 = sift_features
        norm = cv2.NORM_L2
    # ORB+MSD using hamming distance
    elif method == "ORB":
        orb = cv2.ORB_create()
        kp1, desc1 = orb.detectAndCompute(img1_gray, None)
        kp2, desc2 = orb.detectAndCompute(img2_gray, None)
        norm = cv2.NORM_HAMMING
    else:
        msd = cv2.xfeatures2d.MSDDetector_create()
        orb = cv2.ORB_create()
        kp1, desc1 = orb.compute(img1_gray, msd.detect(img1, None))
        kp2, desc2 = orb.compute(img2_gray, msd.detect(img2, None))
        norm = cv2.NORM_HAMMING
    # collecting best matches
    matcher = cv2.BFMatcher(norm, crossCheck=False)
    candidates = matcher.knnMatch(desc1, desc2, k=2)
    best_matches = []
    # finding the matches which can pass the ratio threshold
    for neighbors in candidates:
        if len(neighbors) == 2:
            nearest, second_nearest = neighbors
            if nearest.distance < ratio_threshold * second_nearest.distance:
                best_matches.append(nearest)
    # applying pixel threshold for correct matches
    correct_matches = 0
    for match in best_matches:
        x1, y1 = kp1[match.queryIdx].pt
        x2, y2 = kp2[match.trainIdx].pt

        projected = H_gt @ np.array([x1, y1, 1.0])
        if np.isclose(projected[2], 0.0):
            continue

        predicted_xy = projected[:2] / projected[2]
        error = np.linalg.norm(predicted_xy - np.array([x2, y2]))

        if error < pixel_threshold:
            correct_matches += 1
    # calculating repeatability
    average_keypoints = (len(kp1) + len(kp2)) / 2
    repeatability = correct_matches / average_keypoints
    pipeline_results[method] = (kp1, kp2, best_matches)
    # drawing matches
    match_image = cv2.drawMatches(
        img1, kp1, img2, kp2, best_matches, None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )
    cv2.imwrite(str(output_dir / f"{method}_Matches.png"), match_image)
    # displaying numbers for matches and repeatability results
    print(method)
    print("Keypoints in image 1:", len(kp1))
    print("Keypoints in image 2:", len(kp2))
    print("Matches after Lowe's ratio test:", len(best_matches))
    print("Correct matches:", correct_matches)
    print(f"Repeatability: {round(repeatability * 100, 2)}%")
    print()

    plt.figure(figsize=(16, 6))
    plt.imshow(cv2.cvtColor(match_image, cv2.COLOR_BGR2RGB))
    plt.title(f"{method} matches after Lowe's ratio test")
    plt.axis("off")
    plt.tight_layout()
    plt.show()


# ### Homography Estimation with DLT
# 
# In order to achieve a mean distance from the origin of $\sqrt{2}$, the source and target points are centered and scaled independently. Before constructing the DLT system centering and scaling maintains the coordinates within a comparable numerical scale. Four point pairings result in a $8\times9$ matrix since each pair adds two equations to $Ah=0$. A $3\times3$ homography is created by reshaping the final vector.

# In[7]:


def normalize_points(points):
    # centering the points
    center = points.mean(axis=0)
    shifted = points - center
    mean_distance = np.linalg.norm(shifted, axis=1).mean()

    if np.isclose(mean_distance, 0):
        raise ValueError("The points must have distinct locations.")
    # scaling the points
    scale = np.sqrt(2) / mean_distance
    transform = np.array([
        [scale, 0, -scale * center[0]],
        [0, scale, -scale * center[1]],
        [0, 0, 1],
    ])

    return shifted * scale, transform

points = np.array([[0, 0], [100, 0], [100, 100], [0, 100]])
normalized_points, T = normalize_points(points)

print("Original points:\n", points)
print("Normalized points:\n", np.round(normalized_points, 2))
print("Mean distance from origin:", np.linalg.norm(normalized_points, axis=1).mean())


# The source points are moved 10 pixels down and 25 pixels to the right to obtain the target points. Before building the DLT matrix each target point is normalized independently. Two equations are provided by each correspondence, one for each target coordinate. The matrix $A$ has eight rows and nine columns with four point pairs.

# In[8]:


# shifting original points to get target points
target_points = points + [25, 10]
# normalize each point independently
normalized_target_points, T_target = normalize_points(target_points)

def build_dlt_matrix(source, target):
    rows = []
    # add two equations for each pair
    for (x, y), (u, v) in zip(source, target):
        rows.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        rows.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])

    return np.array(rows)


A = build_dlt_matrix(normalized_points, normalized_target_points)

print("A shape:", A.shape)
print("Rows for the first point pair:\n", A[:2])


# Solving $Ah=0$ provides the homography coefficients. Since $A$ is an $8\times9$ matrix all nine right-singular vectors are obtained using full SVD. A $3\times3$ matrix is created by reshaping the final row of $V^\top$. The residual $\lVert Ah\rVert$ is almost zero.
# 
# The homography is returned to pixel coordinates using the source and target normalization transforms. The expected translation of 25 pixels in $x$ and 10 pixels in $y$ is recovered in the resulting matrix.

# In[9]:


_, _, Vt = np.linalg.svd(A, full_matrices=True)
# taking the right singular vector
h = Vt[-1]
H_normalized = h.reshape(3, 3)

print("Vt shape:", Vt.shape)
print("Normalized homography:\n", np.round(H_normalized, 6))
print("Residual norm:", np.linalg.norm(A @ h))
print()
# convert the homography back to pixel coordinates
H = np.linalg.inv(T_target) @ H_normalized @ T
H = H / H[2, 2]

print("Homography in pixel coordinates:")
print(np.round(H, 6))


# The estimated homography is applied to $(40,60)$ which is a point that was
# not used to build the DLT matrix. The expected position after the
# translation is $(65,70)$. The projected coordinates are divided by
# the third homogeneous component to get the pixel coordinates.
# The reprojection error is about $2\times10^{-14}$ pixels.

# In[10]:


point = np.array([40, 60, 1])
expected = np.array([65, 70])

projected = H @ point
# divide by the third component to recover pixel coordinates
predicted = projected[:2] / projected[2]

error = np.linalg.norm(predicted - expected)

print("Projected point:", np.round(predicted, 6))
print("Expected point:", expected)
print("Reprojection error:", error)


# ### Estimation Function for Homography
# 
# calculateHomography function combines the normalization, DLT, and SVD processes. Point sets that don't offer enough independent equations are rejected by checking the singular values.
# Before the function is applied to the SIFT matches in RANSAC, it is tested on the same translation example.

# In[11]:


def calculateHomography(source_points, target_points):
    source_points = np.asarray(source_points, dtype=float)
    target_points = np.asarray(target_points, dtype=float)
    # four pairs are required
    if source_points.shape != target_points.shape or len(source_points) < 4:
        raise ValueError("At least four point pairs are required.")
    # normalizing the points independently
    source, T_source = normalize_points(source_points)
    target, T_target = normalize_points(target_points)
    # dlt matrix construction
    A = build_dlt_matrix(source, target)
    # use full svd when the system has fewer rows than columns
    _, singular_values, Vt = np.linalg.svd(
        A, full_matrices=A.shape[0] < A.shape[1]
    )
    # reject point pairs that do not constrain a unique homography
    if singular_values[7] <= 1e-12 * singular_values[0]:
        raise ValueError("The point pairs do not define a unique homography.")

    H_normalized = Vt[-1].reshape(3, 3)
    H_estimated = np.linalg.inv(T_target) @ H_normalized @ T_source

    if not np.isclose(H_estimated[2, 2], 0):
        H_estimated = H_estimated / H_estimated[2, 2]

    return H_estimated


test_H = calculateHomography(points, target_points)

print("Estimated homography:\n", np.round(test_H, 6))


# ### Error in Reprojection for Multiple Matches
# 
# The estimated homography is used to project each source point into the target image. The Euclidean distance between the projected position and the matched target point is its reprojection error. In order to prevent them from being counted as inliers, points with a nearly zero homogenous denominator are given infinite error.
# 
# The first target point is shifted by three pixels in $x$ and four pixels in $y$ in order to test the function. As expected, the resulting errors are $[5,0,0,0]$ pixels.

# In[12]:


def geometricDistance(H, source_points, target_points):
    homogeneous = np.column_stack((source_points, np.ones(len(source_points))))
    projected = homogeneous @ H.T
    # only projections that can be converted to pixel coordinates
    valid = ~np.isclose(projected[:, 2], 0)
    predicted = projected[valid, :2] / projected[valid, 2:3]

    errors = np.full(len(source_points), np.inf)
    errors[valid] = np.linalg.norm(predicted - target_points[valid], axis=1)

    return errors

# 4px shift in x and 3px shift in y known error of 5px
test_targets = target_points.copy()
test_targets[0] += [3, 4]

errors = geometricDistance(test_H, points, test_targets)
print("Reprojection errors:", np.round(errors, 6))


# ### Examining a Single RANSAC Sample
# 
# The SIFT matches that passed Lowe's ratio test are the source of the keypoint coordinates. To estimate one candidate homography four distinct matches are chosen using a fixed random seed. Next, the reprojection error is calculated for each of the 1099 matches.
# 
# Since the four sampled points were used to fit the candidate their errors are nearly negligible. 386 matches in the entire set have errors that are less than the 4 pixel threshold.

# In[13]:


sift_kp1, sift_kp2, sift_matches = pipeline_results["SIFT"]
# get the source and target coordinates of the SIFT matches
sift_source = np.array([sift_kp1[m.queryIdx].pt for m in sift_matches])
sift_target = np.array([sift_kp2[m.trainIdx].pt for m in sift_matches])
# select four different matches for one RANSAC trial with a given seed
rng = np.random.default_rng(42)
sample_indices = rng.choice(len(sift_source), size=4, replace=False)

candidate_H = calculateHomography(
    sift_source[sample_indices],
    sift_target[sample_indices],
)
# measure the candidate error 
candidate_errors = geometricDistance(candidate_H, sift_source, sift_target)
candidate_inliers = candidate_errors < 4.0

print("Sample indices:", sample_indices)
print("Sample errors:", np.round(candidate_errors[sample_indices], 6))
print("Inliers:", np.count_nonzero(candidate_inliers), "/", len(sift_matches))


# ### Selecting the Best Candidate
# 
# There are 500 iterations of the four point estimation. A sample is removed if it is unable to define a distinct homography. The number of matches with a reprojection error of less than four pixels determines each candidate's score. There are 1031 inliers for the best candidate.

# In[14]:


def ransac(source_points, target_points, thresh, iterations=500):
    rng = np.random.default_rng(42)
    best_H = None
    best_inliers = None
    best_count = 0

    for _ in range(iterations):
        # draw a new sample for 4 matches
        sample = rng.choice(len(source_points), size=4, replace=False)

        try:
            H = calculateHomography(source_points[sample], target_points[sample])
        except (ValueError, np.linalg.LinAlgError):
            # skip samples that fail to give a homography
            continue

        errors = geometricDistance(H, source_points, target_points)
        inliers = errors < thresh
        count = np.count_nonzero(inliers)
        # retain the candidate with the highest inliner count
        if count > best_count:
            best_H = H
            best_inliers = inliers
            best_count = count

    if best_count < 4:
        raise ValueError("RANSAC did not find a homography with at least four inliers.")

    return best_H, best_inliers


best_H, best_inliers = ransac(sift_source, sift_target, thresh=4.0)

print("Best inlier count:", np.count_nonzero(best_inliers), "/", len(sift_source))


# The best candidate is initially fitted from four points. The final homography is estimated again using all 1,031 inliers of that candidate. After recalculating the errors with the refitted matrix 1030 matches remain below the 4 pixel threshold.

# In[15]:


# refit the homography using all inliers from the best candidate
final_H = calculateHomography(
    sift_source[best_inliers],
    sift_target[best_inliers],
)
# recalculate errors
final_errors = geometricDistance(final_H, sift_source, sift_target)
final_inliers = final_errors < 4.0

print("Refitted homography:\n", np.round(final_H, 6))
print("Inliers before refit:", np.count_nonzero(best_inliers))
print("Inliers after refit:", np.count_nonzero(final_inliers))


# ### Comparing the Ground-Truth Homography
# 
# The same SIFT source points are used for both the matrix in H1to2p and the calculated homography. Their projected positions are separated by an average of 0.513 pixels and a maximum of 1.350 pixels.
# This shows how differently the first image's points are mapped by the two matrices.

# In[16]:


H_gt = np.loadtxt(input_dir / "H1to2p")

print("Ground-truth homography:\n", np.round(H_gt, 6))
print("Estimated homography:\n", np.round(final_H, 6))

source_homogeneous = np.column_stack((sift_source, np.ones(len(sift_source))))
# project the sift source points using the ground truth
gt_projected = source_homogeneous @ H_gt.T
gt_points = gt_projected[:, :2] / gt_projected[:, 2:3]
# measure the distance between the two projected positions
projection_difference = geometricDistance(final_H, sift_source, gt_points)

print("Mean projection difference (px):", round(projection_difference.mean(), 3))
print("Max projection difference (px):", round(projection_difference.max(), 3))


# ### Image Warping and Residual
# 
# The first image is warped onto the pixel grid of the second image. The target is 800 pixels wide and 640 pixels high which gives 512000 output locations. Each location is stored as $(x,y,1)$ for the homography calculation.

# In[17]:


target_height, target_width = img2.shape[:2]
# creating the target grid
target_y, target_x = np.indices((target_height, target_width))
# store each target pixel in homogeneous coordinates
target_grid = np.column_stack((
    target_x.ravel(),
    target_y.ravel(),
    np.ones(target_height * target_width),
))

print("Target image size:", target_height, "x", target_width)
print("Target grid shape:", target_grid.shape)
print("First pixel:", target_grid[0])
print("Last pixel:", target_grid[-1])


# ### Mapping Target Pixels Back to the Source
# 
# Every target pixel is mapped to a sampling point in the first image using the inverse homography. The top-left target pixel is located outside the source image at roughly $(97.29,-145.01)$. The center pixel maps to $(432.86,289.88)$ inside the image. In total, 352312 target pixels have valid source locations.

# In[18]:


H_inverse = np.linalg.inv(final_H)
# map the target grid back into the source image
source_homogeneous = target_grid @ H_inverse.T

w = source_homogeneous[:, 2]
valid_w = ~np.isclose(w, 0)

source_grid = np.full((len(target_grid), 2), np.nan)
# divide by the third coordinate for valid projections
source_grid[valid_w] = source_homogeneous[valid_w, :2] / w[valid_w, None]
# calculating center
center_index = (target_height // 2) * target_width + target_width // 2

print("Source grid shape:", source_grid.shape)
print("Top-left target pixel maps to:", np.round(source_grid[0], 2))
print("Center target pixel maps to:", np.round(source_grid[center_index], 2))
print()

source_height, source_width = img1.shape[:2]

source_x = source_grid[:, 0]
source_y = source_grid[:, 1]

# keep source locations inside the image boundaries
valid_pixels = (
    valid_w
    & (source_x >= 0)
    & (source_x <= source_width - 1)
    & (source_y >= 0)
    & (source_y <= source_height - 1)
)

print("Valid pixels:", np.count_nonzero(valid_pixels), "/", len(target_grid))
print("Top-left pixel is valid:", valid_pixels[0])
print("Center pixel is valid:", valid_pixels[center_index])


# ### Bilinear Interpolation at the Center Pixel
# 
# The center pixel maps to a fractional source position. Color of the center pixel is estimated from the four neighboring pixels. The two horizontal interpolations use the fractional part of $x$ and the vertical interpolation between their results uses the fractional part of $y$. The resulting BGR values are approximately $(54.46,52.74,50.83)$.

# In[19]:


# center pixel coordinates
x, y = source_grid[center_index]

# find the four neighbors around
x0 = int(np.floor(x))
y0 = int(np.floor(y))
x1 = x0 + 1
y1 = y0 + 1

dx = x - x0
dy = y - y0

# interpolate along the upper and lower rows
top = (1 - dx) * img1[y0, x0] + dx * img1[y0, x1]
bottom = (1 - dx) * img1[y1, x0] + dx * img1[y1, x1]
# combine the row values using the vertical weight
center_color = (1 - dy) * top + dy * bottom

print("Source position:", np.round([x, y], 2))
print("Interpolation weights dx, dy:", np.round([dx, dy], 2))
print("Interpolated color (BGR):", np.round(center_color, 2))


# ### Warping the Full Image
# 
# The same interpolation is applied to every valid source location. At the last row or column the neighbor index is limited to the image boundary. Target pixels without a valid source location are
# left black. The warped image has shape $(640,800,3)$ and the center pixel rounds to $(54,53,51)$ in BGR order.

# In[20]:


# same interpolation but this time for all valid source pixels
x = source_x[valid_pixels]
y = source_y[valid_pixels]

x0 = np.floor(x).astype(int)
y0 = np.floor(y).astype(int)
# keep the last neighbor inside the source image
x1 = np.minimum(x0 + 1, source_width - 1)
y1 = np.minimum(y0 + 1, source_height - 1)

dx = (x - x0)[:, None]
dy = (y - y0)[:, None]

top = (1 - dx) * img1[y0, x0] + dx * img1[y0, x1]
bottom = (1 - dx) * img1[y1, x0] + dx * img1[y1, x1]
colors = (1 - dy) * top + dy * bottom

warped_pixels = np.zeros((len(target_grid), 3), dtype=img1.dtype)
# fill only the target pixels with valid source locations
warped_pixels[valid_pixels] = np.rint(colors).astype(img1.dtype)
warped = warped_pixels.reshape(target_height, target_width, 3)

print("Warped image shape:", warped.shape)
print("Center pixel (BGR):", warped[target_height // 2, target_width // 2])

plt.figure(figsize=(8, 6))
plt.imshow(cv2.cvtColor(warped, cv2.COLOR_BGR2RGB))
plt.title("Image 1 warped onto image 2")
plt.axis("off")
plt.show()


# ### Residual in the Overlap Region
# 
# For each color channel, the residual is computed as the absolute difference between the warped image and the second image. The overlap region's pixels are the only ones that are compared. The majority of the graffiti has a dark residual, with the car in the lower right corner and areas with sharp edges showing more noticeable variances.

# In[21]:


# only overlap region
overlap_mask = valid_pixels.reshape(target_height, target_width)
# calculate the absolute difference for each color channel
residual = cv2.absdiff(img2, warped)
# hide pixels outside the overlap region
residual[~overlap_mask] = 0

cv2.imwrite(str(output_dir / "Warped.png"), warped)
cv2.imwrite(str(output_dir / "Residual.png"), residual)

plt.figure(figsize=(8, 6))
plt.imshow(cv2.cvtColor(residual, cv2.COLOR_BGR2RGB))
plt.title("Absolute difference in the overlap region")
plt.axis("off")
plt.show()


# #### Warp Function
# 
# The target grid, inverse mapping, bilinear interpolation and residual calculation are combined in warp function. The function is called with the final RANSAC homography. Both outputs are identical to the images produced in the step by step implementation.

# In[ ]:


def warp(img1, img2, H):
    target_height, target_width = img2.shape[:2]
    source_height, source_width = img1.shape[:2]
    # target grid
    target_y, target_x = np.indices((target_height, target_width))
    target_grid = np.column_stack((
        target_x.ravel(),
        target_y.ravel(),
        np.ones(target_height * target_width),
    ))

    # map target pixels back to source coordinates
    source_homogeneous = target_grid @ np.linalg.inv(H).T
    w = source_homogeneous[:, 2]
    valid_w = ~np.isclose(w, 0)

    source_grid = np.full((len(target_grid), 2), np.nan)
    source_grid[valid_w] = source_homogeneous[valid_w, :2] / w[valid_w, None]

    source_x = source_grid[:, 0]
    source_y = source_grid[:, 1]
    valid = (
        valid_w
        & (source_x >= 0)
        & (source_x <= source_width - 1)
        & (source_y >= 0)
        & (source_y <= source_height - 1)
    )
    # neighbour pixels
    x = source_x[valid]
    y = source_y[valid]
    x0 = np.floor(x).astype(int)
    y0 = np.floor(y).astype(int)
    x1 = np.minimum(x0 + 1, source_width - 1)
    y1 = np.minimum(y0 + 1, source_height - 1)

    dx = (x - x0)[:, None]
    dy = (y - y0)[:, None]
    # interpolate the source colors from four neighboring pixels
    top = (1 - dx) * img1[y0, x0] + dx * img1[y0, x1]
    bottom = (1 - dx) * img1[y1, x0] + dx * img1[y1, x1]
    colors = (1 - dy) * top + dy * bottom

    warped_image = np.zeros_like(img2)
    warped_pixels = warped_image.reshape(-1, img2.shape[2])
    warped_pixels[valid] = np.rint(colors).astype(img2.dtype)

    residual_image = cv2.absdiff(img2, warped_image)
    overlap_mask = valid.reshape(target_height, target_width)
    # keep the residual only in the overlap region
    residual_image[~overlap_mask] = 0

    return warped_image, residual_image


warped_check, residual_check = warp(img1, img2, final_H)

print("Same warped image:", np.array_equal(warped_check, warped))
print("Same residual image:", np.array_equal(residual_check, residual))


# ## Problem 2
# Frames 10 and 11 are taken from the RubberWhale sequence. Both frames have a resolution of $584 \times 388$ pixels. The aim is to estimate how pixels in frame 10 move to frame 11.

# In[ ]:


frame10 = cv2.imread(str(input_dir / "frame10.png"))
frame11 = cv2.imread(str(input_dir / "frame11.png"))

if frame10 is None or frame11 is None:
    raise FileNotFoundError("Could not load the optical flow frames.")

print("Frame 10 shape:", frame10.shape)
print("Frame 11 shape:", frame11.shape)


# The .flo header contains a tag, width and height. The remaining values give the horizontal and vertical displacement $(u,v)$ for each pixel. Reshaping these values gives a $(388,584,2)$ array with the same height and width as the input frames.

# In[32]:


with (input_dir / "flow10.flo").open("rb") as file:
    # read the flow tag and image dimensions
    tag = np.fromfile(file, dtype="<f4", count=1)[0]
    flow_width, flow_height = np.fromfile(file, dtype="<i4", count=2)

    if tag != 202021.25:
        raise ValueError("Invalid .flo file header.")

    flow_values = np.fromfile(file, dtype="<f4")
# store one horizontal and vertical displacement per pixel
flow_gt = flow_values.reshape(flow_height, flow_width, 2)

print("Ground-truth flow shape:", flow_gt.shape)
print("Flow size matches the frames:", flow_gt.shape[:2] == frame10.shape[:2])


# ### Grayscale Conversion and Smoothing
# 
# Both frames are converted to grayscale and scaled to $[0,1]$ as floating-point images. A $5 \times 5$ Gaussian filter with $\sigma=1$ is applied to reduce small intensity variations beforetaking derivatives. The image dimensions stay the same.

# In[35]:


# grayscaled frames
frame10_gray = cv2.cvtColor(frame10, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
frame11_gray = cv2.cvtColor(frame11, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0

print("Frame 10 grayscale shape:", frame10_gray.shape)
print("Frame 11 grayscale shape:", frame11_gray.shape)
print("Frame 10 range:", frame10_gray.min(), frame10_gray.max())
print("Frame 11 range:", frame11_gray.min(), frame11_gray.max())
print()
# gaussian with 5x5 filter and sigma equals to 1
frame10_smooth = cv2.GaussianBlur(frame10_gray, (5, 5), sigmaX=1.0)
frame11_smooth = cv2.GaussianBlur(frame11_gray, (5, 5), sigmaX=1.0)

print("Frame 10 smoothed shape:", frame10_smooth.shape)
print("Frame 11 smoothed shape:", frame11_smooth.shape)
print("Frame 10 smoothed range:", frame10_smooth.min(), frame10_smooth.max())
print("Frame 11 smoothed range:", frame11_smooth.min(), frame11_smooth.max())


# The horizontal and vertical derivatives are calculated on the smoothed frame 10 using $3 \times 3$ Sobel kernels. The vertical kernel is the transpose of the
# horizontal kernel.

# In[36]:


# sobel filter
sobel_x = np.array([
    [-1, 0, 1],
    [-2, 0, 2],
    [-1, 0, 1],
], dtype=np.float32) / 8.0

sobel_y = sobel_x.T
# spatial derivatives
Ix = cv2.filter2D(frame10_smooth, -1, sobel_x)
Iy = cv2.filter2D(frame10_smooth, -1, sobel_y)

print("Ix shape:", Ix.shape)
print("Iy shape:", Iy.shape)
print("Ix range:", Ix.min(), Ix.max())
print("Iy range:", Iy.min(), Iy.max())


# The temporal derivative is calculated by subtracting the smoothed frame 10 from the smoothed frame 11. Vertical edges stand out in $I_x$ because the intensity changes when moving horizontally across them. Horizontal edges stand out in $I_y$ for the same reason in the vertical direction.
# 
# In $I_t$, opposite signs often appear on the two sides of a moving edge. As the edge shifts, some locations become brighter and others become darker. The shared color scale allows the sign and strength of these changes to be compared across the three panels.

# In[37]:


# temporal derivative with forward difference
It = frame11_smooth - frame10_smooth

print("It shape:", It.shape)
print("It range:", It.min(), It.max())

# use the same symmetric color scale for all derivatives
limit = max(np.abs(Ix).max(), np.abs(Iy).max(), np.abs(It).max())

fig, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)

for ax, derivative, title in zip(axes, [Ix, Iy, It], ["Ix", "Iy", "It"]):
    plot = ax.imshow(derivative, cmap="RdBu_r", vmin=-limit, vmax=limit)
    ax.set_title(title)
    ax.axis("off")

fig.colorbar(plot, ax=axes, shrink=0.8)
fig.savefig(output_dir / "Flow_Derivatives.png", dpi=150)
plt.show()


# ### Lucas–Kanade Optical Flow
# 
# Lucas–Kanade method assumes that pixels inside a small window share the same displacement $(u,v)$. Each pixel contributes a row $[I_x,I_y]$ to $A$ and a value $-I_t$ to $b$. For example, a $5 \times 5$ window at the image center gives 25 equations. The resulting system is $A^\top A[u,v]^\top=A^\top b$.

# In[38]:


lk_y = Ix.shape[0] // 2
lk_x = Ix.shape[1] // 2
radius = 2
# select the window around the center pixel
rows = slice(lk_y - radius, lk_y + radius + 1)
cols = slice(lk_x - radius, lk_x + radius + 1)

ix_window = Ix[rows, cols].ravel()
iy_window = Iy[rows, cols].ravel()
it_window = It[rows, cols].ravel()
# build one brightness equation per pixel in the window
A = np.column_stack((ix_window, iy_window))
b = -it_window

AtA = A.T @ A
Atb = A.T @ b

print("A shape:", A.shape)
print("AtA:\n", AtA)
print("Atb:", Atb)


# ### Solving the Center Window
# 
# The smallest eigenvalue of $A^\top A$ is used to check whether the window contains enough gradient information in both directions. Flow is set to zero below a threshold of $10^{-4}$. At the center the smallest eigenvalue is approximately $0.000541$, so the system is solved and gives a displacement of $(2.062,0.144)$ pixels.

# In[39]:


# eigenvalue calculation
min_eigenvalue = np.linalg.eigvalsh(AtA)[0]
# threshold selection
eigenvalue_threshold = 1e-4

if min_eigenvalue < eigenvalue_threshold:
    u, v = 0.0, 0.0
else:
    u, v = np.linalg.solve(AtA, Atb)

print("Minimum eigenvalue:", min_eigenvalue)
print("Threshold:", eigenvalue_threshold)
print("Estimated flow (u, v):", np.round([u, v], 3))


# ### Using Box Filter to Compute Window Sums
# 
# The sums of derivative products inside the window are represented by the entries $A^\top A$ and $A^\top b$. These sums are computed at each pixel via an unnormalized box filter. The values produced by directly creating the local system match the sums at the center.

# In[40]:


window_size = 5
window = (window_size, window_size)
# sum the derivative products without dividing by the window area
sum_xx = cv2.boxFilter(Ix * Ix, -1, window, normalize=False)
sum_xy = cv2.boxFilter(Ix * Iy, -1, window, normalize=False)
sum_yy = cv2.boxFilter(Iy * Iy, -1, window, normalize=False)
sum_xt = cv2.boxFilter(Ix * It, -1, window, normalize=False)
sum_yt = cv2.boxFilter(Iy * It, -1, window, normalize=False)
# check that the center sums match the single window calculation
center_AtA = np.array([
    [sum_xx[lk_y, lk_x], sum_xy[lk_y, lk_x]],
    [sum_xy[lk_y, lk_x], sum_yy[lk_y, lk_x]],
])
center_Atb = -np.array([sum_xt[lk_y, lk_x], sum_yt[lk_y, lk_x]])

print("Window sums shape:", sum_xx.shape)
print("Center AtA matches:", np.allclose(center_AtA, AtA))
print("Center Atb matches:", np.allclose(center_Atb, Atb))


# ### Solving the Systems Across the Image
# 
# The smaller eigenvalue is calculated from the entries of each $2 \times 2$ system. The flow is calculated with the determinant formula only at pixels passing the threshold. For the $5 \times 5$ window total of 170982 pixels pass and the center flow agrees with the single window solution.

# In[41]:


trace = sum_xx + sum_yy
eigenvalue_gap = np.sqrt((sum_xx - sum_yy)**2 + 4 * sum_xy**2)
min_eigenvalues = (trace - eigenvalue_gap) / 2

# keep pixels whose smallest eigenvalue passes the threshold
lk_valid = min_eigenvalues >= eigenvalue_threshold
det = sum_xx * sum_yy - sum_xy**2

b_x = -sum_xt
b_y = -sum_yt

lk_u = np.zeros_like(Ix)
lk_v = np.zeros_like(Iy)

# solve both flow components only at the accepted pixels
lk_u[lk_valid] = ((sum_yy * b_x - sum_xy * b_y)[lk_valid]
                  / det[lk_valid])
lk_v[lk_valid] = ((sum_xx * b_y - sum_xy * b_x)[lk_valid]
                  / det[lk_valid])

print("Pixels above the eigenvalue threshold:", np.count_nonzero(lk_valid))
print("Center flow:", np.round([lk_u[lk_y, lk_x], lk_v[lk_y, lk_x]], 3))


# ### Testing Different Window Sizes
# 
# The box-filter sums, eigenvalue test and flow calculation are combined in lucas_kanade function. The function is run with window sizes of 5, 9 and 15 using the same eigenvalue threshold. The proportion of pixels passing the threshold increases from 75.46% to 94.77% and then to nearly 100%. A larger window uses more samples in each sum.

# In[43]:


def lucas_kanade(Ix, Iy, It, window_size, eigenvalue_threshold):
    window = (window_size, window_size)
    # compute the local system entries using box sums
    sum_xx = cv2.boxFilter(Ix * Ix, -1, window, normalize=False)
    sum_xy = cv2.boxFilter(Ix * Iy, -1, window, normalize=False)
    sum_yy = cv2.boxFilter(Iy * Iy, -1, window, normalize=False)
    sum_xt = cv2.boxFilter(Ix * It, -1, window, normalize=False)
    sum_yt = cv2.boxFilter(Iy * It, -1, window, normalize=False)

    trace = sum_xx + sum_yy
    eigenvalue_gap = np.sqrt((sum_xx - sum_yy)**2 + 4 * sum_xy**2)
    min_eigenvalues = (trace - eigenvalue_gap) / 2
    valid = min_eigenvalues >= eigenvalue_threshold

    det = sum_xx * sum_yy - sum_xy**2
    b_x = -sum_xt
    b_y = -sum_yt

    u = np.zeros_like(Ix)
    v = np.zeros_like(Iy)

    u[valid] = (sum_yy * b_x - sum_xy * b_y)[valid] / det[valid]
    v[valid] = (sum_xx * b_y - sum_xy * b_x)[valid] / det[valid]

    return np.stack((u, v), axis=-1), valid


lk_flows = {}
# compare three window sizes using the same threshold
for window_size in (5, 9, 15):
    flow, valid = lucas_kanade(Ix, Iy, It, window_size, eigenvalue_threshold)
    lk_flows[window_size] = flow

    valid_count = np.count_nonzero(valid)
    valid_percent = 100 * valid_count / valid.size

    print("Window size:", window_size)
    print("Pixels passing the threshold:", valid_count)
    print("Pixels passing the threshold (%):", round(valid_percent, 2))
    print("Center flow:", np.round(flow[lk_y, lk_x], 3))
    print()


# #### Comparing Lucas–Kanade Window Sizes
# 
# The $5 \times 5$ result has a large zero flow region in the lower right. In a small window, a flat area or a single edge may provide too little information to estimate both flow components. Only 75.46% of pixels pass the eigenvalue threshold with this window size. A larger window can include nearby texture and edges with different orientations, so more local systems can be solved. With the $15 \times 15$ window nearly all pixels pass the same threshold.
# 
# A larger window also combines more measurements of the local motion, which can reduce the influence of noisy derivatives. This is also can be seen with the smoother magnitude maps and with the drop in mean endpoint error from 0.7944 to 0.4184 pixels. Since the eigenvalue test uses sums a larger window can also pass the threshold simply by collecting more samples. The endpoint error confirms that the change improved the flow estimates on this pair.
# 
# The trade-off is visible near motion boundaries. A larger window can include pixels from objects with different motions and give them a shared estimate. Some fine transitions become less distinct in the $15 \times 15$ panel even though that window gives the lowest average error here.

# In[44]:


lk_magnitudes = {}
# calculate the magnitude of each flow vector
for window_size, flow in lk_flows.items():
    lk_magnitudes[window_size] = np.linalg.norm(flow, axis=2)

all_magnitudes = np.concatenate([m.ravel() for m in lk_magnitudes.values()])
# use the pooled ninety ninth percentile as the display limit
color_max = np.percentile(all_magnitudes, 99)

fig, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)

for ax, window_size in zip(axes, (5, 9, 15)):
    plot = ax.imshow(lk_magnitudes[window_size], cmap="viridis", vmin=0, vmax=color_max)
    ax.set_title(f"Lucas-Kanade {window_size} x {window_size}")
    ax.axis("off")

fig.colorbar(plot, ax=axes, shrink=0.8, label="Flow magnitude (px)")
fig.savefig(output_dir / "LK_Magnitudes.png", dpi=150)
plt.show()


# ### Horn–Schunck Optical Flow
# 
# Both flow components are initialized to zero. The local average uses the four direct neighbors, each with weight $1/4$. The center and diagonal entries of the averaging kernel are zero.

# In[47]:


hs_u = np.zeros_like(Ix)
hs_v = np.zeros_like(Iy)
# horn-schunck filter
hs_kernel = np.array([
    [0, 1, 0],
    [1, 0, 1],
    [0, 1, 0],
], dtype=np.float32) / 4.0

u_avg = cv2.filter2D(hs_u, -1, hs_kernel)
v_avg = cv2.filter2D(hs_v, -1, hs_kernel)

print("Flow shape:", hs_u.shape)
print("Kernel sum:", hs_kernel.sum())
print("Initial mean flow at center:", u_avg[lk_y, lk_x], v_avg[lk_y, lk_x])


# One update is tested. The brightness error is evaluated using the neighborhood averages
# $\bar{u}$ and $\bar{v}$. The update in the lecture uses error equation given in the below to correct both flow components.
# 
# $$
# c=\frac{I_x\bar{u}+I_y\bar{v}+I_t}{1/\lambda+I_x^2+I_y^2},
# \qquad
# u_{\mathrm{new}}=\bar{u}-I_xc,\quad
# v_{\mathrm{new}}=\bar{v}-I_yc
# $$
# 
# In the first iteration both neighborhood averages are zero so the numerator reduces to $I_t$.

# In[48]:


lambda_value = 10.0
# calculating error and correction
brightness_error = Ix * u_avg + Iy * v_avg + It
correction = brightness_error / (1.0 / lambda_value + Ix**2 + Iy**2)

hs_u_next = u_avg - Ix * correction
hs_v_next = v_avg - Iy * correction

print("Flow shape:", hs_u_next.shape)
print("Center flow after one iteration:", np.round([
    hs_u_next[lk_y, lk_x],
    hs_v_next[lk_y, lk_x],
], 6))


# The flow is updated for 150 iterations with $\lambda=10$. Each iteration uses the same previous flow to calculate both new components. The mean change between consecutive flow fields decreases from 0.005726 pixels at iteration 1 to 0.001202 pixels at iteration 150.

# In[49]:


hs_u_iter = np.zeros_like(Ix)
hs_v_iter = np.zeros_like(Iy)

lambda_value = 10.0
iterations = 150
denominator = 1.0 / lambda_value + Ix**2 + Iy**2
# calculating error and correction for 150 iterations
for iteration in range(1, iterations + 1):
    u_avg = cv2.filter2D(hs_u_iter, -1, hs_kernel)
    v_avg = cv2.filter2D(hs_v_iter, -1, hs_kernel)

    correction = (Ix * u_avg + Iy * v_avg + It) / denominator
    u_new = u_avg - Ix * correction
    v_new = v_avg - Iy * correction
    # calculating mean flow change
    if iteration in (1, 50, 150):
        change = np.hypot(u_new - hs_u_iter, v_new - hs_v_iter).mean()
        print("Iteration:", iteration)
        print("Center flow:", np.round([u_new[lk_y, lk_x], v_new[lk_y, lk_x]], 6))
        print("Mean flow change (px):", round(float(change), 6))
        print()

    hs_u_iter, hs_v_iter = u_new, v_new


# ### Testing Different Lambda Values
# 
# The update is combined in horn_schunck function and run for 150 iterations with $\lambda=10$, $100$ and $1000$. In the formula from lecture, a larger $\lambda$ gives more weight to brightness constancy relative to smoothness. At the center pixel the flow changes from about $(0.425,-0.167)$ for $\lambda=10$ to $(1.503,-0.584)$ for $\lambda=1000$.

# In[51]:


def horn_schunck(Ix, Iy, It, kernel, lambda_value, iterations=150):
    u = np.zeros_like(Ix)
    v = np.zeros_like(Iy)

    denominator = 1.0 / lambda_value + Ix**2 + Iy**2

    for _ in range(iterations):
        previous_u, previous_v = u, v
        u_avg = cv2.filter2D(previous_u, -1, kernel)
        v_avg = cv2.filter2D(previous_v, -1, kernel)

        correction = (Ix * u_avg + Iy * v_avg + It) / denominator
        # compute both neighborhood averages from the previous flow
        u = u_avg - Ix * correction
        v = v_avg - Iy * correction
    # measure the mean flow change in the last iteration
    final_change = np.hypot(u - previous_u, v - previous_v).mean()
    return np.stack((u, v), axis=-1), final_change


hs_flows = {}

for lambda_value in (10, 100, 1000):
    flow, final_change = horn_schunck(Ix, Iy, It, hs_kernel, lambda_value)
    hs_flows[lambda_value] = flow

    print("Lambda:", lambda_value)
    print("Center flow:", np.round(flow[lk_y, lk_x], 6))
    print("Mean change at last iteration (px):", round(float(final_change), 6))
    print()


# #### Comparing Horn–Schunck Lambda Values
# 
# For $\lambda=10$, the $1/\lambda$ term in the update denominator is larger. The brightness correction is therefore smaller and each update stays closer to the neighborhood average. After 150 iterations, the magnitude map is smoother and the arrows are shorter than those of the ground truth in moving regions.
# 
# Increasing $\lambda$ to 100 and 1000 gives the image derivatives more influence on the update. Motion becomes more visible along object boundaries and across the textured surface in the upper right. The mean endpoint error drops from 1.0490 pixels at $\lambda=10$ to 0.5321 pixels at $\lambda=1000$. For this pair and iteration count the stronger brightness correction helps recover motion. The $\lambda=1000$ panel also shows more small local variations in textured regions.

# In[52]:


hs_magnitudes = {}

for lambda_value, flow in hs_flows.items():
    hs_magnitudes[lambda_value] = np.linalg.norm(flow, axis=2)

all_magnitudes = np.concatenate([m.ravel() for m in hs_magnitudes.values()])
# use a common display limit for the three lambda settings
color_max = np.percentile(all_magnitudes, 99)

fig, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)

for ax, lambda_value in zip(axes, (10, 100, 1000)):
    plot = ax.imshow(
        hs_magnitudes[lambda_value], cmap="viridis", vmin=0, vmax=color_max
    )
    ax.set_title(f"Horn-Schunck, lambda = {lambda_value}")
    ax.axis("off")

fig.colorbar(plot, ax=axes, shrink=0.8, label="Flow magnitude (px)")
fig.savefig(output_dir / "HS_Magnitudes.png", dpi=150)
plt.show()


# ### Optical Flow Evaluation
# 
# #### Valid Pixels and Zero-Motion Baseline
# 
# Ground-truth pixels are excluded when either flow component is non-finite or its magnitude exceeds $10^9$. This leaves 222970 valid pixels and excludes 3622 pixels. The endpoint error is the Euclidean distance between the estimated and ground-truth flow vectors. Assigning $(0,0)$ at every pixel gives a mean endpoint error of 1.2560 pixels.

# In[55]:


gt_u = flow_gt[:, :, 0]
gt_v = flow_gt[:, :, 1]
# exclude pixels with unknown ground truth flow
gt_valid = (
    np.isfinite(gt_u)
    & np.isfinite(gt_v)
    & (np.abs(gt_u) <= 1e9)
    & (np.abs(gt_v) <= 1e9)
)

valid_count = np.count_nonzero(gt_valid)

print("Mask shape:", gt_valid.shape)
print("Valid ground-truth pixels:", valid_count)
print("Excluded pixels:", gt_valid.size - valid_count)
print()
# calculate the vector difference only at valid ground truth pixels
def mean_endpoint_error(estimated_flow, ground_truth, valid_mask):
    difference = estimated_flow[valid_mask] - ground_truth[valid_mask]
    errors = np.linalg.norm(difference, axis=1)
    return errors.mean()

zero_flow = np.zeros_like(flow_gt)
baseline_epe = mean_endpoint_error(zero_flow, flow_gt, gt_valid)

print("Zero-motion mean endpoint error (px):", round(float(baseline_epe), 4))


# ### Mean Endpoint Error
# 
# Every estimate is evaluated on the same valid ground-truth pixels. The mean endpoint errors are shown below.
# 
# | Method | Setting | Mean EPE (px) |
# |---|---|---:|
# | Zero motion | $u=v=0$ | 1.2560 |
# | Lucas–Kanade | $5 \times 5$ | 0.7944 |
# | Lucas–Kanade | $9 \times 9$ | 0.5030 |
# | Lucas–Kanade | $15 \times 15$ | 0.4184 |
# | Horn–Schunck | $\lambda=10$ | 1.0490 |
# | Horn–Schunck | $\lambda=100$ | 0.7028 |
# | Horn–Schunck | $\lambda=1000$ | 0.5321 |
# 
# All six estimates have lower error than the zero-motion baseline. Lucas–Kanade with a $15 \times 15$ window gives the lowest error on this frame pair. For Horn–Schunck, $\lambda=1000$ gives the lowest error among the tested settings.

# In[57]:


estimated_flows = {}

for window_size, flow in lk_flows.items():
    label = f"Lucas-Kanade {window_size} x {window_size}"
    estimated_flows[label] = flow

for lambda_value, flow in hs_flows.items():
    label = f"Horn-Schunck lambda = {lambda_value}"
    estimated_flows[label] = flow

epe_scores = {}

for label, flow in estimated_flows.items():
    epe = mean_endpoint_error(flow, flow_gt, gt_valid)
    epe_scores[label] = epe
    print(label, ", Mean EPE (px):", round(float(epe), 4))


# ### Comparing Flow Directions
# 
# The ground-truth flow and the six estimates are displayed over frame 10. Arrows are sampled every 16 pixels at the same valid locations and are enlarged by a factor of five for visibility. Lucas–Kanade with a $15 \times 15$ window and Horn–Schunck with $\lambda=1000$ recover the main leftward direction in the textured upper right region. The arrows for $\lambda=10$ are shorter in the same region.

# In[58]:


# sampled every 16 pixels
step = 16
sample_y, sample_x = np.mgrid[0:gt_valid.shape[0]:step, 0:gt_valid.shape[1]:step]
# select the same valid arrow locations for every plot
sample_valid = gt_valid[sample_y, sample_x]

arrow_x = sample_x[sample_valid]
arrow_y = sample_y[sample_valid]

flows_to_plot = {"Ground truth": flow_gt}
flows_to_plot.update(estimated_flows)

fig, axes = plt.subplots(2, 4, figsize=(16, 7), constrained_layout=True)
# draw all flow vectors with the same arrow scale
for ax, (label, flow) in zip(axes.ravel(), flows_to_plot.items()):
    ax.imshow(frame10_gray, cmap="gray", vmin=0, vmax=1)
    ax.quiver(
        arrow_x, arrow_y,
        flow[arrow_y, arrow_x, 0], flow[arrow_y, arrow_x, 1],
        angles="xy", scale_units="xy", scale=0.2,
        color="cyan", width=0.003,
    )
    ax.set_title(label)
    ax.axis("off")

axes.ravel()[-1].axis("off")
fig.savefig(output_dir / "Flow_Quiver.png", dpi=150)
plt.show()


# There is a difference in the quiver plots on the textured surface in the upper right. The ground truth shows a consistent
# leftward motion. The $15 \times 15$ Lucas–Kanade estimate recovers this direction over much of the surface, while the $5 \times 5$ estimate has more variation in arrow direction and length. For Horn–Schunck, the difference is especially visible in arrow length. At $\lambda=10$, many arrows point in roughly
# the expected direction but are too short. At $\lambda=1000$ lengths are closer to the ground truth in this region.

# ### Reconstructing Frame 10
# 
# The Lucas–Kanade result with a $15 \times 15$ window is used because it has the lowest mean endpoint error. For each location $(x,y)$ in frame 10, frame 11 is sampled at $(x+u,y+v)$ using bilinear interpolation. The reconstructed frame has the same dimensions as frame 10.

# In[59]:


best_label = min(epe_scores, key=epe_scores.get)
best_flow = estimated_flows[best_label]

grid_y, grid_x = np.indices(frame10_gray.shape, dtype=np.float32)
# find the frame eleven sampling coordinates using the estimated flow
map_x = grid_x + best_flow[:, :, 0]
map_y = grid_y + best_flow[:, :, 1]
# reconstruct frame ten by bilinear sampling of frame 11
frame11_back = cv2.remap(
    frame11_gray, map_x, map_y,
    interpolation=cv2.INTER_LINEAR,
    borderMode=cv2.BORDER_CONSTANT,
    borderValue=0,
)

print("Method:", best_label)
print("Warped frame shape:", frame11_back.shape)

plt.figure(figsize=(8, 5))
plt.imshow(frame11_back, cmap="gray", vmin=0, vmax=1)
plt.title("Frame 11 warped back to frame 10")
plt.axis("off")
plt.show()


# ### Residual Before and After Warping
# 
# The absolute intensity differences before and after warping are measured over the same 225346 pixels whose sampling locations stay inside frame 11. The mean residual decreases from 0.0222
# to 0.0066 which is a reduction of about 70%. The lattice and the textured surface become darker in the residual image after warping. Some differences remain around object boundaries.

# In[60]:


height, width = frame11_gray.shape
# use only pixels with sampling coordinates inside frame 11
warp_valid = (
    (map_x >= 0) & (map_x <= width - 1)
    & (map_y >= 0) & (map_y <= height - 1)
)
# calculate the absolute intensity difference before and after warping
residual_before = np.abs(frame10_gray - frame11_gray)
residual_after = np.abs(frame10_gray - frame11_back)

print("Valid warp pixels:", np.count_nonzero(warp_valid))
print("Mean residual before warp:", round(float(residual_before[warp_valid].mean()), 4))
print("Mean residual after warp:", round(float(residual_after[warp_valid].mean()), 4))

before_display = np.where(warp_valid, residual_before, 0)
after_display = np.where(warp_valid, residual_after, 0)
# use the same display scale for both residual images
residual_max = np.percentile(residual_before[warp_valid], 99)

fig, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)

axes[0].imshow(frame11_back, cmap="gray", vmin=0, vmax=1)
axes[0].set_title("Warped frame 11")

axes[1].imshow(before_display, cmap="gray", vmin=0, vmax=residual_max)
axes[1].set_title("Residual before warp")

axes[2].imshow(after_display, cmap="gray", vmin=0, vmax=residual_max)
axes[2].set_title("Residual after warp")

for ax in axes:
    ax.axis("off")

fig.savefig(output_dir / "Flow_Warp_Residual.png", dpi=150)
plt.show()


# Before warping the shifted edges of the lattice and the right surface leave bright outlines in the residual. After warping, these outlines fade out because sampling frame 11 at $(x+u,y+v)$ moves the corresponding structures back toward their positions in frame 10. The mean absolute intensity difference therefore drops from 0.0222 to 0.0066 over the same valid pixels.
# 
# Some bright traces remain around object boundaries. Even a small alignment error can produce a visible intensity difference at a sharp edge.

# ## Conclusion
# 
# On the graffiti image pair, SIFT produces the largest number of correct matches, while ORB gives the highest repeatability. The homography estimated with DLT and RANSAC differs from the ground truth by an average of 0.513 pixels at the projected SIFT point locations.
# 
# On the RubberWhale frame pair, increasing the Lucas–Kanade window size lowers the mean endpoint error for the tested settings. Larger windows use more neighboring gradients which allows the method to estimate motion in areas where the $5 \times 5$ system often falls below the eigenvalue threshold. Within Horn–Schunck, the best result is obtained with $\lambda=1000$. The lowest overall error is 0.4184 pixels with Lucas–Kanade using a $15 \times 15$ window. Using this flow to reconstruct frame 10 also reduces the mean intensity residual by about 70%.
# 
# ## AI Assistance
# 
# ChatGPT was utilized to help with mathematical equation correction and visualization help for comparing the results.
