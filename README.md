# Learning Face-Based Degradation Representations for Real-World Image Super-Resolution

## Overview

This repository contains my implementation and experimental setup based on the paper **“From Face to Natural Image: Learning Real Degradation for Blind Image Super-Resolution”**.

The project focuses on learning degradation representations from low-quality face images and transferring them to natural image super-resolution tasks. The codebase includes training, testing, configuration files, utility scripts, and model-related modules for degradation-aware image restoration.

This repository is mainly used for academic learning, experimentation, and reproduction of the method.

## Original Paper

This project is based on the following work:

**From Face to Natural Image: Learning Real Degradation for Blind Image Super-Resolution**
Authors: Xiaoming Li, Chaofeng Chen, Xianhui Lin, Wangmeng Zuo, Lei Zhang

Please refer to the original paper and official repository for full method details, dataset preparation, and citation information.

## Repository Structure

```text
ReDegNet/
│
├── basicsr/              # BasicSR-related modules and model components
├── docs/                 # Documentation files
├── experiments/          # Experiment configuration files
├── GithubImgs/           # Images used in documentation
├── options/              # Training and testing option files
├── redeg/                # Main ReDegNet-related modules
├── util/                 # Utility scripts
│
├── README.md             # Project documentation
├── requirements.txt      # Python dependencies
├── running_script.txt    # Example running commands
├── setup.py              # Package setup file
└── VERSION               # Version information
```

## Files Not Included

Large files are not included in this GitHub repository.

The following folders are excluded:

```text
TrainData/
CleanTest/
saved_models/
.conda/
.idea/
```

This is because datasets, test images, local environments, and trained model weights can be very large and are not suitable for direct GitHub upload.

Users need to prepare datasets and model checkpoints separately if they want to train or test the project.

## Environment

The project is based on Python and PyTorch.

Install dependencies with:

```bash
pip install -r requirements.txt
```

Depending on your CUDA and PyTorch version, you may need to install the correct PyTorch build manually from the official PyTorch website.

## How to Run

Please refer to:

```text
running_script.txt
```

This file contains example commands for training or testing.

A typical workflow is:

1. Prepare the dataset.
2. Modify the corresponding option file in the `options/` folder.
3. Place pretrained models or checkpoints in the required directory.
4. Run the training or testing script according to `running_script.txt`.

## Notes

* Dataset files are not uploaded to this repository.
* Model checkpoints are not uploaded to this repository.
* Local IDE files and environment folders are ignored.
* This repository is intended for learning, reproduction, and academic experimentation.

## Acknowledgement

This project is based on the paper **“From Face to Natural Image: Learning Real Degradation for Blind Image Super-Resolution”** and its related open-source implementation.

Credit goes to the original authors for the proposed method and original codebase.

## Author

Jiayun Zhang / Vivian
