# VCU Neuroscience Initiative — BIDS conversion pipeline

Code used to clean up and post-process the raw multimodal acquisitions from the VCU
Neuroscience Initiative Multi-Modal Brain Connectivity study into a
[BIDS](https://bids.neuroimaging.io/) dataset.

This repository contains **only the pipeline code**. The raw source data and the
generated BIDS dataset are **not** included: the raw recordings contain participant
identifiers (PII), and the BIDS dataset is published separately as the data release.

## Modalities handled

- Anatomical MRI (T1w MPRAGE, FLAIR) and resting-state fMRI (2 runs)
- Diffusion MRI (multi-shell DTI) and spin-echo EPI field maps
- Physiology (Philips SCANPHYSLOG: pulse-ox + respiration belt)
- EEG (ANT Neuro eego, resting-state + finger-tapping)
- TMS input-output curves with concurrent surface EMG and per-pulse MEPs
