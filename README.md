# Architectural Implementations of the Mistral Model

**Research Portfolio – Rifky Setiawan, Universitas Gadjah Mada (UGM)**

This repository provides an independent, from-scratch implementation of the core architectural components that define the Mistral architecture, as introduced by Jiang et al. (2023). The objective of this project is to present a rigorous examination of the fundamental mechanisms—including Mixture of Experts (MoE), Root Mean Square Normalization (RMSNorm), Rotary Positional Encoding (RoPE), and Sliding Window Attention (SWA) with efficient Key-Value (KV) caching.

## Abstract

Modern Large Language Models (LLMs) rely heavily on architectural optimizations to achieve scalable inference and parameter efficiency. This repository isolates the critical components of the Mistral architecture to analyze their mathematical formulations and computational advantages. By separating these components into modular implementations, the codebase facilitates a deeper understanding of their individual contributions to sequence modeling, specifically concerning O(n) caching strategies and sparse expert routing.

## Architecture Highlights

1. **Mixture of Experts (MoE)**: An implementation of top-k sparse routing that conditionally allocates computational capacity across multiple expert sub-networks, ensuring scalable parameter counts without proportional increases in inference overhead.
2. **Rotary Positional Encoding (RoPE)**: A sequence representation mechanism that utilizes complex-valued rotation to embed relative positional information seamlessly within the attention formulation.
3. **Sliding Window Attention (SWA) and KV Cache**: A systematic approach to mitigating the $O(n^2)$ computational complexity of standard attention mechanisms, employing a rolling buffer KV cache to enable linear-time autoregressive decoding.
4. **Root Mean Square Normalization (RMSNorm)**: A streamlined normalization technique that provides variance scaling without the necessity of mean centering, enhancing computational efficiency.

## Execution Workflow

The repository is organized modularly. Each component resides in its respective directory, accompanied by detailed theoretical documentation and functional Python modules:
- `moe/`: Mixture of Experts routing and aggregation (Shazeer et al., 2017).
- `rms/`: Root Mean Square Normalization logic (Zhang & Sennrich, 2019).
- `rope/`: Rotary Positional Encoding transformations (Su et al., 2021).
- `SWA - Cache/`: Caching utilities and Sliding Window Attention logic (Beltagy et al., 2020; Ainslie et al., 2023).

## Acknowledgments & Research Intent

This implementation serves primarily as an academic artifact to demonstrate architectural comprehension and software engineering proficiency in advanced machine learning contexts. Developed as part of the AI Exploration phase for the **AI Talent Factory** program, it illustrates foundational methodologies for building and scaling deep neural architectures. This codebase is strictly intended for research, study, and portfolio demonstration. All implementations maintain 100% executable functional integrity for integration testing and inference validation.

---
*Author: Rifky Setiawan | Universitas Gadjah Mada (UGM)*
