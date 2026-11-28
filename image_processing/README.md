# Optional image methods

Registration and segmentation implementations use the existing dispatcher and
sample configuration. Images and accepted masks are supplied by the user.
Cell expansion is restricted to the final 4 px setting.

spot_detection/detect_spots.py preserves the original background normalization
and multiscale LoG functions. detect_spots accepts an image and accepted
min_sigma/max_sigma/num_sigma/threshold_rel values and returns spot coordinates.
BACKGROUND_SIGMA=8 is the retained background-filter scale.

spot_assignment/assign_spots.py contains the unchanged formal
reassign_spots_to_mask function. Inputs are the original full spot table,
accepted integer-label 4 px mask, gene list and cell labels; the output is the
4 px count table. It rejects out-of-bounds coordinates rather than silently
changing their assignment.

The supplied downstream matrices are frozen final counts. No image processing
or RNA assignment was rerun during release preparation.
