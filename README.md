# DDPM-Based High-Resolution Image Generation & Reconstruction

This project implements a **Denoising Diffusion Probabilistic Model (DDPM)** using **PyTorch** for high-resolution image generation and reconstruction.

The model learns how to progressively remove noise from images and generate realistic outputs from pure random noise using a custom-built U-Net architecture.

---

# Features

- DDPM implementation from scratch
- Simplified U-Net backbone
- Forward diffusion (noising process)
- Reverse diffusion (denoising process)
- High-resolution image generation
- Image reconstruction from noise
- PSNR and SSIM evaluation
- Mixed precision training
- Gradio app deployment
- Visualization of diffusion steps

---

# Technologies Used

- Python
- PyTorch
- Torchvision
- NumPy
- Matplotlib
- Gradio
- scikit-image

---

# Dataset Options

The project supports datasets such as:

- CelebA-HQ
- FFHQ
- WikiArt

---

# Model Architecture

## Forward Process
Gradually adds Gaussian noise to images over multiple timesteps.

## Reverse Process
A U-Net model learns to predict and remove noise step-by-step.

## U-Net Configuration

- Input: Noisy image + timestep embedding
- Output: Predicted noise
- Channel progression:
  - 64 → 128 → 256
- Residual blocks
- Downsampling and upsampling layers
- Skip connections

---

# Training Details

- Loss Function: Mean Squared Error (MSE)
- Optimizer: AdamW
- Timesteps: 300
- Mixed Precision Training using `torch.cuda.amp`
- Batch Size: 16

---

# Results

The model can:

- Generate realistic images from pure noise
- Reconstruct target images
- Visualize forward and reverse diffusion steps

Evaluation Metrics:
- PSNR
- SSIM

---

# Visualization Outputs

The project visualizes:

- Original images
- Noisy images at different timesteps
- Intermediate denoising steps
- Final generated images

---

# Gradio App

The project includes a Gradio interface that allows users to:

- Start from random noise
- Generate images
- View denoising progression

---

# Project Structure

```bash
├── notebook.ipynb
├── model/
├── outputs/
├── app.py
├── README.md
