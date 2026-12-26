// fLLM CUDA backend: C API (see api.cu). Mirrored by the extern block in backend/cuda.rs.
#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct FllmStream FllmStream;

const char *fllm_cuda_last_error(void);
int fllm_cuda_device_count(void);
int fllm_cuda_device_info(int dev, char *name, size_t name_len, int *cc_major, int *cc_minor, size_t *free_bytes,
                          size_t *total_bytes, int *sm_count);
int fllm_cuda_malloc(int dev, void **ptr, size_t bytes);
int fllm_cuda_free(void *ptr);
int fllm_cuda_h2d_sync(int dev, void *dst, const void *src, size_t bytes);
// Two pinned buffers per device for large uploads (state is created once; != 0: none available). `send` starts the copy of buffer `which`, `wait` ends it.
int fllm_cuda_staging_open(int dev, size_t bytes, void **a, void **b);
int fllm_cuda_staging_send(int dev, int which, void *dst, size_t bytes);
int fllm_cuda_staging_wait(int dev, int which);
int fllm_cuda_memset(int dev, void *ptr, int value, size_t bytes);

FllmStream *fllm_cuda_stream_create(int dev);
void fllm_cuda_stream_destroy(FllmStream *st);
int fllm_cuda_stream_sync(FllmStream *st);
int fllm_cuda_stream_wait_stream(FllmStream *waiter, FllmStream *target);
void *fllm_cuda_stream_native(FllmStream *st);
int fllm_cuda_upload(FllmStream *st, void *dst, const void *src, size_t bytes);
int fllm_cuda_download(FllmStream *st, void *dst, const void *src, size_t bytes);
int fllm_cuda_download_async(FllmStream *st, int slot, const void *src, size_t bytes);
int fllm_cuda_download_wait(FllmStream *st, int slot, void *dst, size_t bytes);
int fllm_cuda_copy(FllmStream *st, void *dst, const void *src, size_t bytes);

int fllm_cuda_linear(FllmStream *st, const void *w, int kind, const float *x, float *y, const float *bias, int rows,
                     int cols, int batch);
// Dense FP16/BF16 linear with fused input/output scaling through cuBLASLt: y = y_scale * (x * x_scale) * W^T + bias.
// Returns 0 on success, -1 when cuBLASLt declines (caller should use the fallback path), > 0 on launch error.
int fllm_cuda_linear_scaled(FllmStream *st, const void *w, int kind, const float *x, float *y, const float *bias, int rows,
                            int cols, int batch, float x_scale, float y_scale);
// Packed ExLlamaV2 / ExLlamaV3 weights (GGUF types 0x80000030 / 0x80000031), read in place without expansion (exl.cu)
int fllm_cuda_linear_exl(FllmStream *st, const void *w, int kind, const float *x, float *y, const float *bias, int rows, int cols, int batch);
int fllm_cuda_linear_nvfp4(FllmStream *st, const void *w, const float *x, float *y, const float *bias, float gscale,
                           int rows, int cols, int batch);
int fllm_cuda_embedding(FllmStream *st, const void *w, int kind, const int64_t *ids, int n, float *out, int cols);
int fllm_cuda_rms_norm(FllmStream *st, const float *x, const float *w, float *out, int rows, int cols, float eps);
int fllm_cuda_rms_norm_grouped(FllmStream *st, const float *x, const float *w, float *out, int rows, int cols, int groups, float eps);
int fllm_cuda_layer_norm(FllmStream *st, const float *x, const float *w, const float *b, float *out, int rows, int cols,
                         float eps);
int fllm_cuda_repack(FllmStream *st, void *dst, const void *src, int kind, size_t rows, size_t cols);
int fllm_cuda_gather_rows(FllmStream *st, float *dst, const float *src, const int32_t *idx, const float *w, int n, int row_len);
int fllm_cuda_scatter_add_rows(FllmStream *st, float *dst, const float *src, const int32_t *idx, const float *w, int n, int row_len);
int fllm_cuda_zero(FllmStream *st, void *ptr, size_t bytes);
int fllm_cuda_host_register(int dev, void *ptr, size_t bytes);
int fllm_cuda_host_unregister(void *ptr);
int fllm_cuda_moe_route(FllmStream *st, const float *logits, int32_t *ids, float *w, int rows, int experts, int k,
                        int normalize, float scale);
int fllm_cuda_moe_combine(FllmStream *st, float *out, const float *y, const float *w, int tokens, int k, int hidden);
int fllm_cuda_moe_linear(FllmStream *st, const void *const *tab, const void *const *btab, int kind, const int32_t *ids,
                         const float *x, float *y, int rows, int cols, int slots, int xdiv, int act_dt);
int fllm_cuda_moe_linear_scaled(FllmStream *st, const void *const *tab, const void *const *btab, const float *w_scales, int kind,
                                const int32_t *ids, const float *x, float *y, int rows, int cols, int slots, int xdiv, int act_dt);
int fllm_cuda_moe_linear_glu_scaled(FllmStream *st, const void *const *wtab_gate, const void *const *wtab_up,
                                    const void *const *btab_gate, const void *const *btab_up, const float *w_scales, int kind,
                                    const int32_t *ids, const float *x, float *y, int rows, int cols, int slots, int xdiv, int glu_mode,
                                    float alpha, float limit, int act_dt);
int fllm_cuda_moe_route2(FllmStream *st, const float *logits, const float *bias, int32_t *ids, float *w, int rows, int experts, int k,
                         int sigmoid, int normalize, float scale, float eps, int groups, int groups_used, int top2);
int fllm_cuda_device_sync(int dev);
int fllm_cuda_moe_align(FllmStream *st, const int32_t *ids, int32_t *sorted, int32_t *block_expert, int32_t *num_post, int pairs,
                        int expert_offset, int num_local, int block);
int fllm_cuda_moe_align_masked(FllmStream *st, const int32_t *ids, const signed char *mask, int32_t *sorted, int32_t *block_expert,
                               int32_t *num_post, int pairs, int num_local, int block);
int fllm_cuda_moe_grouped_supported(int kind, int cols, int block);
int fllm_cuda_moe_grouped(FllmStream *st, int kind, int glu, const void *const *wtab, const void *const *wtab2, const void *const *btab,
                          const void *const *btab2, const float *w_scales, const float *x, const float *pw, float *y, const int32_t *sorted,
                          const int32_t *block_expert, const int32_t *num_post, int rows, int cols, int pairs, int xdiv, int block,
                          int max_blocks, int glu_mode, float alpha, float limit, int act_dt);
int fllm_cuda_moe_combine2(FllmStream *st, float *out, const float *y, const float *w, const float *shared, const float *gate, int tokens,
                           int k, int hidden, int act_dt);
int fllm_cuda_moe_gate_scale(FllmStream *st, float *gate, const float *x, const float *g, int tokens, int hidden, int act_dt);
int fllm_cuda_swiglu_oai(FllmStream *st, const float *gate, const float *up, float *out, size_t count, float alpha, float limit);
int fllm_cuda_glu(FllmStream *st, const float *gate, const float *up, float *out, size_t count, int mode);
int fllm_cuda_residual(FllmStream *st, float *x, const float *res, size_t count, float scale);
int fllm_cuda_rope(FllmStream *st, float *q, float *k, const int32_t *positions, int rows, const float *cs,
                   const float *sn, int heads, int kv_heads, int dim, int half_, int neox);
int fllm_cuda_kv_write(FllmStream *st, const float *src, uint16_t *pool_layer, const int32_t *slots, int rows, int kv,
                       int kind, int group, int scale_base_words);
// Fused decode kernels (fused.cu). They return 3 without launching anything when the fusion is off or does not apply to the call, 0 after
// the launch, anything else is an error. quant: what the GEMM that follows reads (0 nothing, 1 Marlin FP16, 2 NVFP4, 3 int8 for a
// Q4_K / Q5_K / Q6_K weight of type `kind`).
int fllm_cuda_add_rms_norm(FllmStream *st, float *x, const float *branch, float scale, const float *w, float *out, int rows, int cols,
                           float eps, int quant, int kind, const void *next_w, int next_rows);
int fllm_cuda_linear_q4z_add_norm(FllmStream *st, const void *w, int group, const float *act, float *res, const float *bias, int rows,
                                  int cols, int batch, const int *perm, float scale, const float *nw, float *out, float eps, int quant,
                                  int kind);
int fllm_cuda_rope_kv_f32(FllmStream *st, float *q, const float *k, const float *v, uint16_t *pool_k_layer, uint16_t *pool_v_layer,
                          const int32_t *positions, const int32_t *slots, int rows, const float *cs, const float *sn, int heads,
                          int kv_heads, int dk, int dv, int half_, int neox);
// which: 0 add + norm, 1 norm + quantization, 2 rotary + cache write, 3 gated activation + int8 quantization; on 1 / 0 forces, -1 = environment
int fllm_cuda_set_fuse(int which, int on);
int fllm_cuda_attention(FllmStream *st, const float *q, const uint16_t *kpool_layer, const uint16_t *vpool_layer,
                        float *out, const int64_t *tables_host, size_t tables_len, const int64_t *lengths_host,
                        int rows, const float *sinks, const float *alibi, int heads, int kv_heads, int dk, int dv,
                        int stride, int block_size, int kind, int kgroup, int vgroup, int kscale_base,
                        int vscale_base, float scale, float softcap, int window, int chunk);

// KV cache layout of one pool (src/kv_format.rs): format code, values per slot, values per scale group, head width,
// log2(group) (-1: one group per head) and the 16-bit-word offsets of the planes relative to the layer start.
typedef struct FllmKvDesc {
    int fmt, kv, group, dim, gshift, gps;  // gps: scale groups per slot (kv / group)
    int64_t hi_off, scale_off, min_off;
} FllmKvDesc;
int fllm_cuda_kvq_write(FllmStream *st, const float *src, uint16_t *pool_layer, const int32_t *slots, int rows,
                        const FllmKvDesc *desc);
int fllm_cuda_kvq_attention(FllmStream *st, const float *q, const uint16_t *kpool_layer, const uint16_t *vpool_layer,
                            float *out, const int64_t *tables_host, size_t tables_len, const int64_t *lengths_host,
                            int rows, const float *sinks, const float *alibi, int heads, int kv_heads, int dk, int dv,
                            int stride, int block_size, const FllmKvDesc *kd, const FllmKvDesc *vd, float scale,
                            float softcap, int window, int chunk);

int fllm_cuda_attn_encoder(FllmStream *st, const float *q, const float *k, const float *v, float *out,
                           const int32_t *cu_seqlens_host, int batch_size, int total_tokens,
                           int heads, int kv_heads, int head_dim, float scale, int window,
                           const int32_t *global_tokens_host, int num_global);
int fllm_cuda_tree_attention(FllmStream *st, const float *q, const uint16_t *kpool_layer,
                             const uint16_t *vpool_layer, float *out, const int64_t *tables,
                             const int64_t *lengths, const uint8_t *tree_mask, int prefix_len,
                             int num_nodes, int rows, int heads, int kv_heads, int dk, int dv,
                             int stride, int block_size, int kind, float scale, float softcap);
int fllm_cuda_spec_verify(FllmStream *st, const int32_t *draft, const int32_t *target,
                          int num_draft, int32_t *out_accepted, int32_t *out_next,
                          int64_t *seq_length);

int fllm_cuda_conv_resid2(FllmStream *st, const void *runs, int nruns, int channels, int taps, size_t state_off,
                          const float *x, const float *convw, const float *dyn, int dyn_heads, float out_scale, float *out);
int fllm_cuda_conv_resid2_ckpt(FllmStream *st, const void *runs, int nruns, int channels, int taps, size_t state_off,
                               const float *x, const float *convw, const float *dyn, int dyn_heads, float out_scale, float *out,
                               const uint64_t *ckpt_ptrs, int ckpt_stride);
int fllm_cuda_rel_attention2(FllmStream *st, const float *q, const float *rel, const float *profile, const float *sinks,
                             const uint16_t *kpool, const uint16_t *vpool, float *out, const int64_t *tables_host,
                             size_t tables_len, const int64_t *lengths_host, int rows, int heads, int kv_heads, int hd, int d_rel,
                             int extent, int window, int log_floor, float log_alpha, float scale, int stride, int block_size);
int fllm_cuda_ink2_clip(FllmStream *st, float *out, const float *x, const float *scale, int n_vecs, int dim, int scale_len, float threshold);
int fllm_cuda_ink2_mix(FllmStream *st, float *out, const void *const *states_host, int n_states, const float *query, int rows,
                       int n_queries, int hidden, float eps);
int fllm_cuda_ink2_pair_norm(FllmStream *st, float *out, const float *a, const float *b, int rows, int hidden, float eps);
int fllm_cuda_ink2_blend(FllmStream *st, float *out, const float *cur, const float *msg, const float *forget, const float *gain, size_t count);
int fllm_cuda_ink2_loop_ctrl(FllmStream *st, float *out, const float *cur, const float *msg, const float *w_down, const float *w_gain,
                             const float *w_forget, float *work, int rows, int hidden, int rank, float eps);
int fllm_cuda_dspark_prep(FllmStream *st, const float *state, const void *w1, int w1_kind, int w1_rows, float w1_scale,
                          const int32_t *tok_dev, const float *tail_row, const float *f_rnn, float *jp_in, int rank, int hidden);
int fllm_cuda_dspark_gru(FllmStream *st, const float *jp_out, float *state, float *markov, int rank);
int fllm_cuda_dspark_argmax_add(FllmStream *st, const float *a, const float *b, int vocab, int32_t *out_dev);

int fllm_cuda_attn_encoder_causal(FllmStream *st, const float *q, const float *k, const float *v, float *out,
                                  int seq_len, int heads, int kv_heads, int head_dim, float scale,
                                  const uint8_t *valid_mask_host, int has_mask);
int fllm_cuda_adaln_modulate(FllmStream *st, float *out, const float *x, const float *scale, int rows, int dim);
// Steps of an image block in one pass; -1: operands the kernels do not take, nothing was launched.
int fllm_cuda_norm_then(FllmStream *st, const float *x, const float *w, const float *a, const float *b, float *out, int rows, int cols, float eps,
                        int layer_norm, int gate_mode);
int fllm_cuda_norm_rope(FllmStream *st, const float *q, const float *k, const float *qw, const float *kw, float *q_out, float *k_out,
                        const int32_t *positions, int rows, const float *cs, const float *sn, int heads, int dim, float eps);
int fllm_cuda_concat_gelu(FllmStream *st, const float *a, const float *b, float *out, int rows, int a_cols, int b_cols);
int fllm_cuda_tanh_gate_residual(FllmStream *st, float *x, const float *branch, const float *gate, int rows, int dim);
int fllm_cuda_conv2d_nchw(FllmStream *st, float *out, const float *x, const float *weight, const float *bias,
                          int c_in, int h, int w, int c_out, int kh, int kw, int pad);
void fllm_cuda_conv2d_free_scratch(int dev);
// buffers of the large matrix products that belong to the calling thread
void fllm_cuda_product_free_scratch(int dev);
int fllm_cuda_group_norm_nchw(FllmStream *st, float *out, const float *x, const float *weight, const float *bias,
                              int c, int h, int w, int num_groups, float eps, int silu);
int fllm_cuda_upsample_nearest_2x(FllmStream *st, float *out, const float *x, int c, int h, int w);
int fllm_cuda_copy_range(FllmStream *st, void *dst, size_t dst_off, const void *src, size_t src_off, size_t len);
int fllm_cuda_transpose_2d(FllmStream *st, float *out, const float *x, int rows, int cols);
// 1: products of many rows with GGUF weights run fastest from the plain blocks (NVIDIA with cuBLASLt)
int fllm_cuda_dequant_gemm_ready();
int fllm_cuda_relative_l1(FllmStream *st, const float *a, const float *b, size_t n, float *host_out);
int fllm_cuda_row_add_broadcast(FllmStream *st, float *x, const float *bias, int rows, int dim);
int fllm_cuda_row_gate_residual(FllmStream *st, float *x, const float *branch, const float *gate, int rows, int dim);
int fllm_cuda_quick_gelu(FllmStream *st, float *out, const float *x, size_t n);
int fllm_cuda_attn_bias(FllmStream *st, float *out, const float *q, const float *k, const float *v,
                        const float *bias, int seq_len, int heads, int kv_heads, int head_dim, float scale);

int fllm_cuda_wan_rope_3d(FllmStream *st, float *x, const float *cos_t, const float *sin_t,
                          int tokens, int heads, int head_dim);
int fllm_cuda_wan_attn_cross(FllmStream *st, float *out, const float *q, const float *k, const float *v,
                             int q_len, int kv_len, int heads, int kv_heads, int head_dim, float scale);
int fllm_cuda_wan_rms_norm_channel(FllmStream *st, float *out, const float *x, const float *gamma,
                                   int channels, int spatial, float eps);
int fllm_cuda_wan_modulate_token(FllmStream *st, float *out, const float *x, const float *scale,
                                 const float *shift, size_t count);
int fllm_cuda_wan_gate_residual_token(FllmStream *st, float *x, const float *branch, const float *gate,
                                      size_t count);
int fllm_cuda_wan_conv2d_s2_pad0101(FllmStream *st, float *out, const float *x, const float *weight,
                                    const float *bias, int c_in, int h, int w, int c_out);
int fllm_cuda_conv2d_s2_pad1(FllmStream *st, float *out, const float *x, const float *weight,
                             const float *bias, int c_in, int h, int w, int c_out);
int fllm_cuda_wan_dup_up_3d(FllmStream *st, float *out, const float *x,
                            int in_c, int out_c, int h, int w, int ft, int fs, int df);
int fllm_cuda_wan_avg_down_3d(FllmStream *st, float *out, const float *x,
                              int in_c, int out_c, int t, int h, int w, int ft, int fs);

#ifdef __cplusplus
}
#endif
