## problem 1

- [+] best matches
  - [+] filter the starter's k-NN matches with Lowe's ratio test
  - [+] save a best-match visualization for each pipeline
- [+] repeatability
  - [+] project matched points from image 1 to image 2
  - [+] choose a pixel threshold and count correct matches
  - [+] divide correct matches by the average keypoint count and compare pipelines
- [+] homography estimation
  - [+] implement DLT with SVD
  - [+] implement RANSAC and refit the homography using its inliers
  - [+] compare the estimate with
- [+] warping
  - [+] warp image 1 onto the image 2 grid
  - [+] save the warped image and residual

## problem 2

- [+] input and derivatives
  - [+] load both frames and read the ground truth
  - [+] convert the frames to grayscale in [0, 1] and Gaussian-smooth
  - [+] compute and display Ix, Iy and It
- [ ] Lucas-Kanade
  - [ ] solve the local systems and apply the minimum-eigenvalue threshold
  - [ ] compare window sizes 5, 9 and 15
- [ ] Horn-Schunck
  - [ ] implement the iterative update from the lecture
  - [ ] compare lambda values 10, 100 and 1000
- [ ] evaluation
  - [ ] plot ground-truth and estimated flows with quiver plots
  - [ ] reconstruct frame 10 from frame 11 and display the residuals
  - [ ] report mean endpoint error for all six settings and the zero-motion baseline

## report

- [ ] methods
- [ ] prepare figures
- [ ] discuss results

## submission

- [ ]