# Data from: Quantifying changes on optical coherence tomography in eyes receiving treatment for neovascular age-related macular degeneration

## INTRODUCTION

This CSV dataset (AMD_longitudinal_MEH_v1.csv) is associated with the paper Moraes et al. Quantifying changes on optical coherence tomography in eyes receiving treatment for neovascular age-related macular degeneration. Ophthalmology Science. (2024). Available at: [https://doi.org/10.1016/j.xops.2024.100570](https://doi.org/10.1016/j.xops.2024.100570)

The dataset comprises anonymised metadata and OCT segmentation data of patients undergoing treatment for wet AMD.

## DATA FIELDS

ID				Anonymous ID - an integer indicating the ID of the patient 

DaysSinceBaseline		Replaces visit dates of patient. Baseline is denoted as '0' for the day the first eye was treated with an injection

Eye				Left or Right

FirstTreatedEye			The eye that first received an injection (Left or Right)

Gender				Male or female

Neurosensory	Number of voxels segmented as the feature neurosensory retina (NSR)

RPE		Number of voxels segmented as the feature retinal pigment epithelium (RPE)

IRF		Number of voxels segmented as the feature intraretinal fluid (IRF)

SRF		Number of voxels segmented as the feature subretinal fluid (SRF)

SHRM		Number of voxels segmented as the feature subretinal hyperreflective material (SHRM)

Drusenoid_PED		Number of voxels segmented as the feature drusen

Serous_PED		Number of voxels segmented as the feature serous pigment epithelium detachment (sPED)

Fibrovascular_PED		Number of voxels segmented as the feature fibrovascular pigment epithelium detachment (fvPED)

grouped_ethnicity		Ethnic groups combined into: 'White', 'Black', 'Asian', 'Other or unknown'

grouped_VA Visual acuity groups 

grouped_age			Age groups of 50-59, 60-69, 70-79, >80, or NULL if unknown.

NOTES

\* Cells with NA indicate missing data

\* Each voxel equates to 2.60 x 11.72 x 47.24 μm in the A-scan, B-scan, and C-scan directions, respectively

\* Each eye included in the dataset is given a unique ID. To ensure anonymisation, it is not possible to link a patient’s two eyes if the individual has both eyes in the dataset

\* All OCT data is captured using 3DOCT-2000 devices (Topcon Corp., Tokyo, Japan). All images comprise 512*885*128 voxels covering a volume of 6x6x2.3mm

\* Segmentation data was output using a deep learning segmentation model described further in De Fauw et al. Clinically applicable deep learning for diagnosis and referral in retinal disease. Nature Medicine (2018); and Yim and Chopra et al. Predicting conversion to wet age-related macular degeneration using deep learning. Nature Medicine. (2020)



## Version changes

24-Oct-2024 

Provided IDs for longitudinal tracking.
