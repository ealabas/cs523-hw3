import os
import random
import numpy as np
import cv2
from matplotlib import pyplot as plt

METHOD = 'SIFT'  # Options: 'SIFT', 'MSDDetector', 'ORB'

# NOTE: Install opencv-contrib-python (required for xfeatures2d / MSDDetector).
# Do NOT install both opencv-python and opencv-contrib-python in the same environment:
#   pip uninstall opencv-python
#   pip install opencv-contrib-python

os.makedirs('output', exist_ok=True)

# Read the images
img1 = cv2.imread('input/img1.ppm')
img2 = cv2.imread('input/img2.ppm')

cv2.imwrite('input/img1.png', img1)
cv2.imwrite('input/img2.png', img2)

# Convert the images to grayscale
img1_gray = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
img2_gray = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)


if METHOD == 'SIFT':
    print('Calculating SIFT features...\n')

    # Create a SIFT object
    sift = cv2.SIFT_create()

    # Get the keypoints and the descriptors
    keypoints1, descriptors1 = sift.detectAndCompute(img1_gray, None)
    keypoints2, descriptors2 = sift.detectAndCompute(img2_gray, None)
    # keypoints object includes position, size, angle, etc.
    # descriptors is an array. For SIFT, each row is a 128-length feature vector.

    print('Descriptor 1 :', len(descriptors1))
    print('Descriptor 2 :', len(descriptors2))

elif METHOD == 'MSDDetector':
    print('Calculating MSDDetector keypoints and ORB features...\n')

    # Create an MSDDetector object (requires opencv-contrib-python)
    msd = cv2.xfeatures2d.MSDDetector_create()

    keypoints1 = msd.detect(img1, None)
    keypoints2 = msd.detect(img2, None)

    # Use a separate descriptor extractor (ORB)
    orb = cv2.ORB_create()

    # Compute descriptors at MSD keypoint locations
    keypoints1, descriptors1 = orb.compute(img1_gray, keypoints1)
    keypoints2, descriptors2 = orb.compute(img2_gray, keypoints2)
    print('Descriptor 1 :', len(descriptors1))
    print('Descriptor 2 :', len(descriptors2))

elif METHOD == 'ORB':
    print('Calculating ORB features...\n')

    # Create an ORB object
    orb = cv2.ORB_create()
    keypoints1, descriptors1 = orb.detectAndCompute(img1_gray, None)
    keypoints2, descriptors2 = orb.detectAndCompute(img2_gray, None)
    print('Descriptor 1 :', len(descriptors1))
    print('Descriptor 2 :', len(descriptors2))


# Draw the keypoints
img1_key = np.zeros_like(img1)
img1_key = cv2.drawKeypoints(
    image=img1,
    outImage=img1_key,
    keypoints=keypoints1,
    flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS,
    color=(0, 0, 255),
)
img2_key = np.zeros_like(img2)
img2_key = cv2.drawKeypoints(
    image=img2,
    outImage=img2_key,
    keypoints=keypoints2,
    flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS,
    color=(0, 0, 255),
)

# Save the keypoint visualizations
cv2.imwrite(f'output/{METHOD}_Keypoints_1.png', img1_key)
cv2.imwrite(f'output/{METHOD}_Keypoints_2.png', img2_key)

# Create a brute-force descriptor matcher object
# Both ORB and MSDDetector+ORB produce binary (uint8) descriptors -> use NORM_HAMMING
if METHOD in ('ORB', 'MSDDetector'):
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
else:
    bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)

matching = bf.knnMatch(descriptors1, descriptors2, k=2)

print('# of matches between descriptors:', len(matching))

# ------------------------------------------------------------------------
# Problem 1(a): Best Matches
# Filter matches (e.g., using Lowe's ratio test) and visualize/save the best matches.

# print("Best Matches:", len(bestMatches))
# cv2.imwrite(f"output/{METHOD}_Matches.png", best_match_img)

# ------------------------------------------------------------------------
# Problem 1(b): Repeatability
# Load ground-truth homography from 'input/H1to2p' and compute repeatability.

# h_mat = np.loadtxt('input/H1to2p')
# print("Repeatability:", repeatability)

# ------------------------------------------------------------------------
# Problem 1(c): Homography Estimation with RANSAC

# def calculateHomography(correspondences):

# Calculate the geometric distance between estimated points and original points
# def geometricDistance(correspondence, h):

# def ransac(corr, thresh):

# print("Given homography matrix:")
# print(h_mat)
# print("RANSAC homography matrix:")
# print(finalH)

# ------------------------------------------------------------------------
# Problem 1(d): Image Warping and Residual

# def warp(img1, img2, H):

# warped, residual = warp(img1, img2, finalH)
# cv2.imwrite("output/Warped.png", warped)
# cv2.imwrite("output/Residual.png", residual)
