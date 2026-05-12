# DeepIPR-Extended: Passport-based DNN Ownership Verification 🛡️

[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/release/python-380/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.8+-orange.svg)](https://pytorch.org/)

This repository provides an extended, monolithic, and easy-to-use implementation of **DeepIPR** (Deep Neural Network Ownership Verification with Passports). 

Unlike the original scattered repository, this version integrates the core Passport Convolution layers, the entire ResNet family (ResNet18 to ResNet152), and flipping attack evaluations into a **single, highly optimized execution script**.

> **🌟 Key Hack / Innovation in this Repo:**
> We introduced a **Forced Gamma Sign Alignment** mechanism at the computational graph level, ensuring the scale factor $\gamma$ strictly aligns with the predefined Signature $B$ during forward propagation, drastically accelerating signature convergence.

## 🚀 Features
- **Monolithic Design:** Everything you need (Model, Dataloader, Training Loop, Attack Eval) in one file (`extended_deepipr.py`).
- **Full ResNet Family:** Supports `resnet18`, `resnet34`, `resnet50`, `resnet101`, and `resnet152`.
- **Built-in Attack Simulation:** Automatically evaluates the model's robustness against **Flipping Attacks** (Ambiguity/Removal attacks) at the end of training.
- **Argparse Controlled:** Easily tune hyperparameters without modifying the code.

## 🛠️ Installation

Clone the repository and install the required dependencies:

```bash
git clone [https://github.com/lshy5228-cell/DeepIPR-Extended.git](https://github.comlshy5228-cell/DeepIPR-Extended.git)
cd DeepIPR-Extended
pip install -r requirements.txt
