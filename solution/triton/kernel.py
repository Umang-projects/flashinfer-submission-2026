"""
Triton Kernel Implementation for FlashInfer Competition.
Optimized for NVIDIA B200 (Blackwell) using FP8 and Atomic Scatter-Add.
"""

import torch
import triton
import triton.language as tl

# ====================== 1. UTILS & QUANTIZATION KERNEL ======================
@triton.jit
def _quant_kernel(x_ptr, y_ptr, scale_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    scale = tl.load(scale_ptr)
    val = (x / scale).to(tl.float8e4nv)
    tl.store(y_ptr + offsets, val, mask=mask)

def quantize_fp8(x):
    n_elements = x.numel()
    finfo = torch.finfo(torch.float8_e4m3fn)
    scale = x.abs().max().clamp(min=1e-6) / finfo.max
    scale_gpu = scale.reshape(1).contiguous()
    y = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
    _quant_kernel[grid](x, y, scale_gpu, n_elements, BLOCK_SIZE=BLOCK_SIZE)
    return y, scale

# ====================== 2. ATOMIC SCATTER ADD KERNEL ======================
@triton.jit
def _scatter_add_kernel(
    source_ptr, index_ptr, out_ptr,
    stride_sm, stride_sk,
    stride_om, stride_ok,
    N_TOKENS, HIDDEN,
    BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr
):
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    mask_m = offs_m < N_TOKENS
    mask_k = offs_k < HIDDEN
    
    source_ptrs = source_ptr + (offs_m[:, None] * stride_sm + offs_k[None, :] * stride_sk)
    vals = tl.load(source_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)

    indices = tl.load(index_ptr + offs_m, mask=mask_m, other=0)
    out_ptrs = out_ptr + (indices[:, None] * stride_om + offs_k[None, :] * stride_ok)
    tl.atomic_add(out_ptrs, vals, mask=mask_m[:, None] & mask_k[None, :])

def fast_scatter_add(out, source, indices):
    N_TOKENS, HIDDEN = source.shape
    BLOCK_M = 128
    BLOCK_K = 128
    grid = (triton.cdiv(N_TOKENS, BLOCK_M), triton.cdiv(HIDDEN, BLOCK_K))
    _scatter_add_kernel[grid](
        source, indices, out,
        source.stride(0), source.stride(1),
        out.stride(0), out.stride(1),
        N_TOKENS, HIDDEN,
        BLOCK_M=BLOCK_M, BLOCK_K=BLOCK_K
    )

# ====================== 3. FP8 GEMM KERNELS ======================
@triton.jit
def gemm_bias_relu_fp8_kernel(
    x_ptr, w1_ptr, b1_ptr, hidden_ptr, scale_x_ptr, scale_w_ptr, 
    M, K, N, stride_xm, stride_xk, stride_w1n, stride_w1k, stride_hm, stride_hn, 
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr
):
    pid_m = tl.program_id(0); pid_n = tl.program_id(1)
    scale_x = tl.load(scale_x_ptr); scale_w = tl.load(scale_w_ptr)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        x_ptrs = tl.make_block_ptr(x_ptr, (M, K), (stride_xm, stride_xk), (pid_m*BLOCK_M, k), (BLOCK_M, BLOCK_K), (1,0))
        w_ptrs = tl.make_block_ptr(w1_ptr, (N, K), (stride_w1n, stride_w1k), (pid_n*BLOCK_N, k), (BLOCK_N, BLOCK_K), (1,0))
        acc += tl.dot(tl.load(x_ptrs, boundary_check=(0,1)), tl.load(w_ptrs, boundary_check=(0,1)).T)
    
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    b1 = tl.load(b1_ptr + offs_n, mask=offs_n < N, other=0.0)
    hidden_val = tl.maximum(acc * (scale_x * scale_w) + b1[None,:], 0.0).to(tl.bfloat16)
    
    hidden_ptrs = tl.make_block_ptr(hidden_ptr, (M, N), (stride_hm, stride_hn), (pid_m*BLOCK_M, pid_n*BLOCK_N), (BLOCK_M, BLOCK_N), (1,0))
    tl.store(hidden_ptrs, hidden_val, boundary_check=(0,1))

@triton.jit
def gemm_bias_fp8_kernel(
    hidden_ptr, w2_ptr, b2_ptr, out_ptr, scale_h_ptr, scale_w_ptr, 
    M, N, K, stride_hm, stride_hn, stride_w2k, stride_w2n, stride_om, stride_ok, 
    BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr, BLOCK_N: tl.constexpr
):
    pid_m = tl.program_id(0); pid_k = tl.program_id(1)
    scale_h = tl.load(scale_h_ptr); scale_w = tl.load(scale_w_ptr)
    acc = tl.zeros((BLOCK_M, BLOCK_K), dtype=tl.float32)
    for n in range(0, N, BLOCK_N):
        h_ptrs = tl.make_block_ptr(hidden_ptr, (M, N), (stride_hm, stride_hn), (pid_m*BLOCK_M, n), (BLOCK_M, BLOCK_N), (1,0))
        w_ptrs = tl.make_block_ptr(w2_ptr, (K, N), (stride_w2k, stride_w2n), (pid_k*BLOCK_K, n), (BLOCK_K, BLOCK_N), (1,0))
        acc += tl.dot(tl.load(h_ptrs, boundary_check=(0,1)), tl.load(w_ptrs, boundary_check=(0,1)).T)
    
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    b2 = tl.load(b2_ptr + offs_k, mask=offs_k < K, other=0.0)
    out_val = (acc * (scale_h * scale_w) + b2[None,:]).to(tl.bfloat16)
    
    out_ptrs = tl.make_block_ptr(out_ptr, (M, K), (stride_om, stride_ok), (pid_m*BLOCK_M, pid_k*BLOCK_K), (BLOCK_M, BLOCK_K), (1,0))
    tl.store(out_ptrs, out_val, boundary_check=(0,1))

# ====================== 4. MAIN WRAPPER FOR FLASHINFER BOT ======================
def fused_moe_forward(hidden_states: torch.Tensor, 
                      w1: torch.Tensor, 
                      w2: torch.Tensor, 
                      gating_output: torch.Tensor, 
                      topk: int = 8):
    """
    Entry point for the FlashInfer evaluation bot.
    Automatically handles FP8 quantization on the fly.
    """
    x = hidden_states
    M, hidden = x.shape
    num_experts = w1.shape[0]
    # Handle different w1 shape formats safely
    Inter = w1.shape[1] if w1.shape[2] == hidden else w1.shape[2]
    
    # Standard Router Logic (gating_output contains logits)
    scores = torch.softmax(gating_output.float(), dim=-1)
    topk_val, topk_idx = torch.topk(scores, k=topk, dim=-1)
    topk_val = topk_val / topk_val.sum(dim=-1, keepdim=True)
    flat_idx = topk_idx.view(-1)
    flat_val = topk_val.view(-1)
    sort_idx = torch.argsort(flat_idx)
    perm_tokens = x[sort_idx // topk]
    expert_counts = torch.bincount(flat_idx, minlength=num_experts).int()
    expert_offsets = torch.cumsum(expert_counts, dim=0) - expert_counts
    
    # Initialize output buffer
    out = torch.zeros_like(x, dtype=torch.bfloat16)

    # Tuning params
    BLOCK_M = 128
    BLOCK_N = 128
    BLOCK_K = 128
    WARPS = 8
    STAGES = 3

    # FlashInfer models typically don't pass bias, creating dummy biases to satisfy kernel
    b1_dummy = torch.zeros((num_experts, Inter), device=x.device, dtype=torch.float32)
    b2_dummy = torch.zeros((num_experts, hidden), device=x.device, dtype=torch.float32)

    # Global input quantization
    perm_tokens_fp8, perm_tokens_scale = quantize_fp8(perm_tokens)

    for e in range(num_experts):
        start = expert_offsets[e].item()
        end = start + expert_counts[e].item()
        if start == end: continue
        M_e = end - start
        
        # Slicing
        x_fp8 = perm_tokens_fp8[start:end]
        
        # On-the-fly weight quantization for the bot's tensors
        w1_e_fp8, w1_e_scale = quantize_fp8(w1[e])
        
        expert_hidden = torch.empty((M_e, Inter), device=x.device, dtype=torch.bfloat16)
        grid1 = (triton.cdiv(M_e, BLOCK_M), triton.cdiv(Inter, BLOCK_N))
        
        gemm_bias_relu_fp8_kernel[grid1](
            x_fp8, w1_e_fp8, b1_dummy[e], expert_hidden, 
            perm_tokens_scale, w1_e_scale, M_e, hidden, Inter, 
            x_fp8.stride(0), x_fp8.stride(1), 
            w1_e_fp8.stride(0), w1_e_fp8.stride(1), 
            expert_hidden.stride(0), expert_hidden.stride(1), 
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K, num_warps=WARPS, num_stages=STAGES
        )
        
        h_fp8, h_scale = quantize_fp8(expert_hidden)
        w2_e_fp8, w2_e_scale = quantize_fp8(w2[e])
        
        expert_out = torch.empty((M_e, hidden), device=x.device, dtype=torch.bfloat16)
        grid2 = (triton.cdiv(M_e, BLOCK_M), triton.cdiv(hidden, BLOCK_K))
        
        gemm_bias_fp8_kernel[grid2](
            h_fp8, w2_e_fp8, b2_dummy[e], expert_out, 
            h_scale, w2_e_scale, M_e, Inter, hidden, 
            h_fp8.stride(0), h_fp8.stride(1), 
            w2_e_fp8.stride(0), w2_e_fp8.stride(1), 
            expert_out.stride(0), expert_out.stride(1), 
            BLOCK_M=BLOCK_M, BLOCK_K=BLOCK_K, BLOCK_N=BLOCK_N, num_warps=WARPS, num_stages=STAGES
        )

        # Weighting and Atomic Scatter Reduce
        weights_e = flat_val[sort_idx[start:end]][:, None]
        weighted_out = expert_out * weights_e
        orig_pos = (sort_idx[start:end] // topk)
        
        fast_scatter_add(out, weighted_out, orig_pos)
        
    return out