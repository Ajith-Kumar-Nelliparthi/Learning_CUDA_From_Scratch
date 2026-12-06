#include <utils.h>

template <const int kHeadDim,
    const int kMmaAtomM,
    const int kMmaAtomN,
    const int kMmaAtomK,
    const int kMmaTileSeqLenQ,
    const int kMmaTileSeqLenK,
    const int kMmaTileSeqLenP,
    const int kMmaTileHeadDimV,
    const int kWarpTileSeqLenQ,
    const int kWarpTileSeqLenK,
    const int kWarpTileSeqLenP,
    const int kWarpTileHeadDimV,
    const int kOStorageAccFloat32,
    const int kStage,
    const int kPadQ,
    const int kPadK, const int kPadV>
__global__ void __launch_bounds__(WARP_SIZE * kMmaTileSeqLenQ * kMmaTileSeqLenK)
    flash_attn_mma_stages_split_q_tiling_qk_kernel(half *Q, half *K, half *V, half *O, int QKV_seqlen, int QKV_head) {
    static_assert(kMmaAtomM == 16 && kMmaAtomN == 8 && kMmaAtomK == 16);
    static_assert(kMmaTileSeqLenQ <= 8 && kMmaTileSeqLenK == 1);
    static_assert(kMmaTileSeqLenP <= 8 && kMmaTileHeadDimV == 1);
    static_assert(kWarpTileSeqLenQ == 1 && kWarpTileSeqLenK <= 16);
    static_assert(kWarpTileSeqLenP == 1 && kWarpTileHeadDimV == (kHeadDim / (kMmaAtomN * kMmaTileHeadDimV)));
    static_assert(kOStorageAccFloat32 == 0 || kOStorageAccFloat32 == 1);
    static_assert(kStage < 3 && kStage > 0);
    static_assert(kPadQ >= 0 && kPadQ % 8 == 0); // 0,8,16
    static_assert(kPadK >= 0 && kPadK % 8 == 0); // 0,8,16
    static_assert(kPadV >= 0 && kPadV % 8 == 0); // 0,8,16
    constexpr int Br = kMmaAtomM * kMmaTileSeqLenQ * kWarpTileSeqLenQ;
    constexpr int Bc = kMmaAtomN * kMmaTileSeqLenK * kWarpTileSeqLenK;
    static_assert(Br >= Bc);
    constexpr int kNumThreads = WARP_SIZE * kMmaTileSeqLenQ * kMmaTileSeqLenK;
    const int Tc = div_ceil(QKV_seqlen, Bc);
    const float scale = 1.0f / sqrt((float)kHeadDim);

    const int QKV_batch_id = blockIdx.y / QKV_head;
    const int QKV_head_id = blockIdx.y % QKV_head;
    const int Q_tile_id = blockIdx.x;
    const int O_tile_id = Q_tile_id;
    const int tid = threadIdx.x;
    const int warp_id = tid / WARP_SIZE;
    const int lane_id = tid % WARP_SIZE;
    const int warp_QP = warp_id;
    const int warp_KV = 0;

    const int Q_gmem_offset = ((QKV_batch_id * QKV_head * QKV_seqlen * kHeadDim) + (QKV_head_id * QKV_seqlen * kHeadDim));
    const int K_gmem_offset = ((QKV_batch_id * QKV_head * QKV_seqlen * kHeadDim) + (QKV_head_id * QKV_seqlen * kHeadDim));
    const int V_gmem_offset = Q_gmem_offset;
    const int O_gmem_offset = Q_gmem_offset;

    int load_smem_Q_Br = (tid / (kNumThreads / Br));
    int load_smem_Q_d = (tid % (kNumThreads / Br)) * (kMmaAtomK / (kNumThreads / Br));
    int load_smem_K_Bc = (tid / (kNumThreads / Bc));
    int load_smem_K_d = (tid % (kNumThreads / Bc)) * (kMmaAtomK / (kNumThreads / Bc));
    int load_smem_V_Bc = (tid / (kNumThreads / kMmaAtomK));
    int load_smem_V_d = (tid % (kNumThreads / kMmaAtomK)) * (kHeadDim / (kNumThreads / kMmaAtomK));

    int load_gmem_Q_Br = Q_tile_id * Br + load_smem_Q_Br;
    if (load_gmem_Q_Br >= QKV_seqlen) return;
    constexpr bool kIsVCanLoadIn128b = (kHeadDim / (kNumThreads / kMmaAtomK)) % 8 == 0;
    constexpr bool kIsVCanLoadIn64b = (kHeadDim / (kNumThreads / kMmaAtomK)) % 4 == 0;
    static_assert(kIsVCanLoadIn128b || kIsVCanLoadIn64b, "V can't load in 128b or 64b");

    extern __shared__ half smem[];
    constexpr int Q_tile_size = Br * (kMmaAtomK + kPadQ);
    constexpr int K_tile_size = Bc * (kMmaAtomK + kPadK);
    constexpr int V_tile_size = kMmaAtomK * (kHeadDim + kPadV);
    half *Q_tile_smem = smem;
    half *K_tile_smem = Q_tile_smem + kStage * Q_tile_size;
    half *V_tile_smem = Q_tile_smem;

    uint32_t smem_Q_base_ptr = __cvta_generic_to_shared();
    uint32_t smem_K_base_ptr = __cvta_generic_to_shared();
    uint32_t smem_V_base_ptr = __cvta_generic_to_shared();

    float lane_block_row_max_old[kWarpTileSeqLenQ][2];
    float lane_block_row_sum_old[kWarpTileSeqLenQ][2];
    fill_2D_regs<float, kWarpTileSeqLenQ, 2>(lane_block_row_max_old, -INFINITY);
    fill_2D_regs<float, kWarpTileSeqLenQ, 2>(lane_block_row_sum_old, 0.0f);

    uint32_t R_Q[kWarpTileSeqLenQ][4];
    uint32_t R_K[kWarpTileSeqLenQ][2];
    uint32_t R_V[kWarpTileHeadDimV][2];
    uint32_t R_S[kWarpTileSeqLenQ][kWarpTileSeqLenK][2];
    uint32_t R_P[kWarpTileSeqLenP][kWarpTileHeadDimV][2];
    uint32_t R_O[kWarpTileSeqLenP][kWarpTileHeadDimV][2];
    uint32_t R_D[kWarpTileSeqLenP][kWarpTileHeadDimV][(kOStorageAccFloat32) ? 4 : 2];
    fill_3D_regs<uint32_t, kWarpTileSeqLenP, kWarpTileHeadDimV, ((kOStorageAccFloat32) ? 4 : 2)>(R_D, 0);

#pragma unroll 1
    for (int tile_K_seqlen = 0; tile_K_seqlen < Tc; tile_K_seqlen++) {
        if constexpr(kStage > 1) {
    #pragma unroll
            for (int stage = 0; stage < (kStage - 1); stage++) {
                int load_gmem_Q_d = load_smem_Q_d;
                int load_gmem_Q_addr = Q_gmem_offset + load_gmem_Q_Br * kHeadDim + load_gmem_Q_d;
                uint32_t load_smem_Q_ptr = (smem_Q_base_ptr + 
                                        (stage * Q_tile_size + load_smem_Q_Br * (kHeadDim + kPadQ) + load_smem_Q_d) * sizeof(half));
            #pragma unroll
                for (int i = 0; i < (kMmaAtomK / (kNumThreads / Br)); i += 8) {
                    CP_ASYNC_CG(load_smem_Q_ptr + i * 2, &Q[load_gmem_Q_addr + i], 16);
                }
                CP_ASYNC_COMMIT_GROUP();

                // K g2s
                int load_gmem_K_Bc = (tile_K_seqlen * Bc) + load_smem_K_Bc;
                int load_gmem_K_d = (stage * kMmaAtomK) + load_smem_K_d;
                int load_gmem_K_addr = K_gmem_offset + load_gmem_K_Bc * kHeadDim + load_gmem_K_d;
                uint32_t load_smem_K_ptr = (smem_K_base_ptr + 
                                            (stage * K_tile_size + load_smem_K_Bc * (kHeadDim + kPadK) + load_smem_K_d) * sizeof(half));
            #pragma unroll
                for (int i = 0; i < (kMmaAtomK / (kNumThreads / Bc)); i += 8) {
                    CP_ASYNC_CG(load_smem_K_ptr + i * 2, &K[load_gmem_K_addr + i], 16);
                }
                CP_ASYNC_COMMIT_GROUP();
            }
            CP_ASYNC_WAIT_GROUP(kStage - 2);
            __syncthreads();
        }
        
        // loop over K<d>
        fill_3D_regs<uint32_t, kWarpTileSeqLenQ, kWarpTileSeqLenK, 2>(R_S, 0);
    #pragma unroll
        for (int tile_K_d = 0; tile_K_d < (kHeadDim / kMmaAtomK); tile_K_d++) {
            int smem_sel = (tile_K_d) % kStage;
            int smem_sel_next = (tile_K_d + (kStage - 1)) % kStage;

            if constexpr(kStage > 1) {
                if ((tile_K_d + 1) < (kHeadDim / kMmaAtomK)) {
                    // Q tile into g2s
                    int load_gmem_Q_d = ((tile_K_d + 1) * kMmaAtomK) + load_smem_Q_d;
                    int load_gmem_Q_addr = Q_gmem_offset + load_gmem_Q_Br * kHeadDim + load_gmem_Q_d;
                    uint32_t load_smem_Q_ptr = (smem_Q_base_ptr + (smem_sel_next * Q_tile_size +
                                        load_smem_Q_Br * (kHeadDim + kPadQ) + load_smem_Q_d) * sizeof(half));
                #pragma unroll
                    for (int i = 0; i < (kMmaAtomK / (kNumThreads / Bc)); i += 8) {
                        CP_ASYNC_CG(load_smem_Q_ptr + i * 2, &Q[load_gmem_Q_addr + i], 16);
                    }
                    CP_ASYNC_COMMIT_GROUP();

                    // next K tile g2s
                    int load_gmem_K_Bc = tile_K_seqlen * Bc + load_smem_K_Bc;
                    int load_gmem_K_d = ((tile_K_d + 1) * kMmaAtomK) + load_smem_K_d;
                    int load_gmem_K_addr = K_gmem_offset + load_gmem_K_Bc * kHeadDim + load_gmem_K_d;
                    uint32_t load_smem_K_ptr = (smem_K_base_ptr + (smem_sel_next * K_tile_size +
                                        load_smem_K_Bc * (kHeadDim + kPadK) + load_smem_K_d) * sizeof(half));
                #pragma unroll
                    for (int i = 0; i < (kMmaAtomK / (kNumThreads / Bc)); i += 8) {
                        CP_ASYNC_CG(load_smem_K_ptr + i * 2, &K[load_gmem_K_addr + i], 16);
                    }
                    CP_ASYNC_COMMIT_GROUP();
                }
            } else {
                // Q tile g2s
                int load_gmem_Q_d = (tile_K_d * kMmaAtomK) + load_smem_Q_d;
                int load_gmem_Q_addr = Q_gmem_offset + load_gmem_Q_Br * kHeadDim + load_gmem_Q_d;
                uint32_t load_smem_Q_ptr = (smem_Q_base_ptr + (smem_sel * Q_tile_size +
                                            load_smem_Q_Br * (kHeadDim + kPadQ) + load_smem_Q_d) * sizeof(half));
            #pragma unroll
                for (int i = 0; i < (kMmaAtomK / (kNumThreads / Br)); i += 8) {
                    CP_ASYNC_CG(load_smem_Q_ptr + i * 2, &Q[load_gmem_Q_addr + i], 16);
                }
                CP_ASYNC_COMMIT_GROUP();

                // curr K tile g2s
                int load_gmem_K_Bc = (tile_K_seqlen * Bc) + load_smem_K_Bc;
                int load_gmem_K_d = (tile_K_d * kMmaAtomK) + load_smem_K_d;
                int load_gmem_K_addr = K_gmem_offset + load_gmem_K_Bc * kHeadDim + load_gmem_K_d;
                uint32_t load_smem_K_ptr = (smem_K_base_ptr + (smem_sel * K_tile_size + 
                                            load_smem_K_Bc * (kHeadDim + kPadK) + load_smem_K_d) * sizeof(half));
            #pragma unroll
                for (int i = 0; i < (kHeadDim / (kNumThreads / Bc)); i += 8) {
                    CP_ASYNC_CG(load_smem_K_ptr + i * 2, &K[load_gmem_K_addr + i], 16);
                }
                CP_ASYNC_COMMIT_GROUP();

                CP_ASYNC_WAIT_GROUP(0);
                __syncthreads();
            }
            // Q s2r
            static_assert(kWarpTileSeqLenQ == 1);
            {
                int warp_smem_Q_Br = warp_QP * (kMmaAtomM * kWarpTileSeqLenQ) + 0 * kMmaAtomM;
                int lane_smem_Q_Br = warp_smem_Q_Br + lane_id % 16;
                int lane_smem_Q_d = (lane_id / 16) * 8;
                uint32_t lane_smem_Q_ptr = (smem_Q_base_ptr + (smem_sel * Q_tile_size
                                            + lane_smem_Q_Br * (kMmaAtomK + kPadQ) + lane_smem_Q_d) * sizeof(half));
                LDMATRIX_X4(R_Q[0][0], R_Q[0][1], R_Q[0][2], R_Q[0][3], lane_smem_Q_ptr);
            }
            // K from s2r
        #pragma unroll
            for (int j = 0; j < kWarpTileSeqLenK; j++) {
                int warp_smem_K_Bc = warp_KV * (kMmaAtomN * kWarpTileSeqLenK) + j * kMmaAtomN;
                int lane_smem_K_Bc = warp_smem_K_Bc + lane_id % 8;
                int lane_smem_K_d = ((lane_id / 8) % 2) * 8;
                uint32_t lane_smem_K_ptr = (smem_K_base_ptr + (smem_sel * K_tile_size +
                                            lane_smem_K_Bc * (kMmaAtomK + kPadK) + lane_smem_K_d) * sizeof(half));
                LDMATRIX_X2(R_S[j][0], R_K[j][1], lane_smem_K_ptr);
            }
            if constexpr(kStage < 2) {
                __syncthreads();
            }

            // mma compute
            static_assert(kWarpTileSeqLenQ == 1);
            {
            #pragma unroll
                for (int j = 0; j < kWarpTileSeqLenK; j++) {
                    HMMA16816(R_S[0][j][0], R_S[0][j][1], R_Q[0][0], R_Q[0][1], R_Q[0][2],
                    R_Q[0][3], R_K[j][0], R_K[j][1], R_S[0][j][0],
                    R_S[0][j][1]);
                }
            }
            if constexpr(kStage > 1) {
                CP_ASYNC_WAIT_GROUP(kStage - 2);
                __syncthreads();
            }
        }
        __syncthreads();

        // V g2s
        if constexpr(kStage > 1) {
        #pragma unroll
            for (int stage = 0; stage < (kStage - 1); stage++) {
                int load_gmem_V_Bc = ((tile_K_seqlen * Bc) + (stage * kMmaAtomK) + load_smem_V_Bc);
                int load_gmem_V_d = load_smem_V_d;
                int load_gmem_V_addr = V_gmem_offset + load_gmem_V_Bc * kHeadDim + load_gmem_V_d;
                uint32_t load_smem_V_ptr = (smem_V_base_ptr + (stage * V_tile_size +
                                            load_smem_V_Bc * (kHeadDim + kPadV) + load_smem_V_d) * sizeof(half));
                if constexpr(kIsVCanLoadIn128b) {
                #pragma unroll
                    for (int i = 0; i < (kMmaAtomK / (kNumThreads / kMmaAtomK)); i += 8) {
                        CP_ASYNC_CG(load_smem_V_ptr + i * 2, &V[load_gmem_V_addr + i], 16);
                    }
                } else {
                #pragma unroll
                    for (int i = 0; i < (kMmaAtomK / (kNumThreads / kMmaAtomK)); i += 4) {
                        CP_ASYNC_CA(load_smem_V_ptr + i * 2, &V[load_gmem_V_addr + i], 8);
                    }
                }
                CP_ASYNC_COMMIT_GROUP();
            }
        }

        // online softmax
        float lane_row_max_new[kWarpTileSeqLenQ][2];
        float lane_row_sum_new[kWarpTileSeqLenQ][2];
        fill_2D_regs<float, kWarpTileSeqLenQ, 2>(lane_row_max_new, -INFINITY);
        fill_2D_regs<float, kWarpTileSeqLenQ, 2>(lane_row_sum_new, 0.0f);

        static_assert(kWarpTileSeqLenQ == 1);
        {
        #pragma unroll
            for (int j = 0; j < kWarpTileSeqLenK; j++) {
                half *t_hptr_S_0_1 = reinterpret_cast<half *>(&(R_S[0][j][0]));
                float top_max_0 = 
                    __half2float(__hmax(t_hptr_S_0_1[0], t_hptr_S_0_1[1])) * scale;
                float top_max_1 = 
                    __half2float(__hmax(t_hptr_S_0_1[2], t_hptr_S_0_1[3])) * scale;
                lane_row_max_new[0][0] = max(lane_row_max_new[0][0], top_max_0);
                lane_row_max_new[0][1] = max(lane_row_max_new[0][1], top_max_1);
            }
            lane_row_max_new[0][0] = warp_reduce_max<float, 4>(lane_row_max_new[0][0]);
            lane_row_max_new[0][1] = warp_reduce_max<float, 4>(lane_row_max_new[0][1]);
        }
        static_assert(kWarpTileSeqLenQ == 1);
        {

            float block_row_max_new_0 = lane_row_max_new[0][0];
            float block_row_max_new_1 = lane_row_max_new[0][1];

            float block_row_max_old_0 = lane_block_row_max_old[0][0];
            float block_row_max_old_1 = lane_block_row_max_old[0][1];

            block_row_max_new_0 = max(block_row_max_old_0, block_row_max_new_0);
            block_row_max_new_1 = max(block_row_max_old_1, block_row_max_new_1);

    #pragma unroll
            for (int j = 0; j < kWarpTileSeqLenK; j++) {
                half *t_hptr_S_0_1 = reinterpret_cast<half *>(&(R_S[0][j][0]));
                float4 t_reg_S_0_1;
                t_reg_S_0_1.x = __expf(__fmaf_rn(__half2float(t_hptr_S_0_1[0]), scale, -block_row_max_new_0));
                t_reg_S_0_1.y = __expf(__fmaf_rn(__half2float(t_hptr_S_0_1[1]), scale, -block_row_max_new_0));
                t_reg_S_0_1.z = __expf(__fmaf_rn(__half2float(t_hptr_S_0_1[2]), scale, -block_row_max_new_1));
                t_reg_S_0_1.w = __expf(__fmaf_rn(__half2float(t_hptr_S_0_1[3]), scale, -block_row_max_new_1));

                lane_row_sum_new[0][0] += (t_reg_S_0_1.x + t_reg_S_0_1.y);
                lane_row_sum_new[0][1] += (t_reg_S_0_1.z + t_reg_S_0_1.w);

                t_hptr_S_0_1[0] = __float2half_rn(t_reg_S_0_1.x);
                t_hptr_S_0_1[1] = __float2half_rn(t_reg_S_0_1.y);
                t_hptr_S_0_1[2] = __float2half_rn(t_reg_S_0_1.z);
                t_hptr_S_0_1[3] = __float2half_rn(t_reg_S_0_1.w);
            }
            lane_row_sum_new[0][0] = warp_reduce_sum<float, 4>(lane_row_sum_new[0][0]);
            lane_row_sum_new[0][1] = warp_reduce_sum<float, 4>(lane_row_sum_new[0][1]);
        }

        if constexpr(kStage > 1) {
            CP_ASYNC_WAIT_GROUP(kStage - 2);
            __syncthreads();
        }
        fill_3D_regs<uint32_t, kWarpTileSeqLenP, kWarpTileHeadDimV, 2>(R_O, 0);
    #pragma unroll
        for (int tile_V_Bc = 0; tile_V_Bc < (Bc / kMmaAtomK); ++tile_V_Bc) {
            int smem_sel = (tile_V_Bc) % kStage;
            int smem_sel_next = (tile_V_Bc + (kStage - 1)) % kStage;

            if constexpr(kStage > 1) {
                if ((tile_V_Bc + 1) < (Bc / kMmaAtomK)) {
                    int load_gmem_V_Bc = ((tile_K_seqlen * Bc) + (tile_V_Bc + 1) * kMmaAtomK + load_smem_V_Bc);
                    int load_gmem_V_d = load_smem_V_d;
                    int load_gmem_V_addr = V_gmem_offset + load_gmem_V_Bc * kHeadDim + load_gmem_V_d;
                    uint32_t load_smem_V_ptr = (smem_V_base_ptr + (smem_sel_next * V_tile_size + 
                                        load_smem_V_Bc * (kHeadDim + kPadV) + load_smem_V_d) * sizeof(half));
                    if constexpr(kIsVCanLoadIn128b) {
                    #pragma unroll
                        for (int i = 0; i < (kHeadDim / (kNumThreads / kMmaAtomK)); i += 8) {
                            CP_ASYNC_CG(load_smem_V_ptr + i * 2, &V[load_gmem_V_addr + i], 16);
                        }
                    } else {
                    #pragma unroll
                        for (int i = 0; i < (kHeadDim / (kNumThreads / kMmaAtomK)); i += 4) {
                            CP_ASYNC_CA(load_smem_V_ptr + i * 2, &V[load_gmem_V_addr + i], 8);
                        }
                    }
                    CP_ASYNC_COMMIT_GROUP();
                }
            } else {
                int load_gmem_V_Bc = ((tile_K_seqlen * Bc) + (tile_V_Bc * kMmaAtomK) +
                              load_smem_V_Bc); // 0~15
                int load_gmem_V_d = load_smem_V_d;
                int load_gmem_V_addr =
                    (V_gmem_offset + load_gmem_V_Bc * kHeadDim + load_gmem_V_d);
                uint32_t load_smem_V_ptr =
                    (smem_V_base_ptr +
                    (smem_sel * V_tile_size + load_smem_V_Bc * (kHeadDim + kPadV) +
                    load_smem_V_d) *
                        sizeof(half));
                if constexpr(kIsVCanLoadIn128b) {
                #pragma unroll
                    for (int i = 0; i < (kHeadDim / (kNumThreads / kMmaAtomK)); i += 8) {
                        CP_ASYNC_CG(load_smem_V_ptr + i * 2, &V[load_gmem_V_addr + i], 16);
                    }
                } else {
                #pragma unroll
                    for (int i = 0; i < (kHeadDim / (kNumThreads / kMmaAtomK)); i += 4) {
                        CP_ASYNC_CA(load_smem_V_ptr + i * 2, &V[load_gmem_V_addr + i], 8);
                    }
                }
                CP_ASYNC_COMMIT_GROUP();
                CP_ASYNC_WAIT_GROUP(0);
                __syncthreads();
            }
            // V s2r
        #pragma unroll
            for (int j = 0; j < kWarpTileHeadDimV; j++) {
                int warp_smem_V_d = warp_KV * (kMmaAtomN * kWarpTileHeadDimV) + j * kMmaAtomN;
                int lane_smem_V_Bc = lane_id % 16;
                int lane_smem_V_d = warp_smem_V_d;
                uint32_t lane_smem_V_ptr = (smem_V_base_ptr + (smem_sel * V_tile_size + lane_smem_V_Bc * (kHeadDim + kPadV) + lane_smem_V_d) * sizeof(half));
                LDMATRIX_X2(R_V[j][0], R_V[j][1], lane_smem_V_ptr);
            }
            if constexpr(kStage < 2) {
                __syncthreads();
            }

            int w = tile_V_Bc * 2;
            static_assert(kWarpTileSeqLenP == 1);
            {
            #pragma unroll
                for (int j = 0; j < kWarpTileHeadDimV; j++) {
                    HMMA16816(R_O[0][j][0], R_O[0][j][1], R_S[0][w][0], R_S[0][w][1],
                                R_S[0][w + 1][0], R_S[0][w + 1][1], R_V[j][0], R_V[j][1],
                                R_O[0][j][0], R_O[0][j][1]);
                }
            }
            if constexpr(kStage > 1) {
                CP_ASYNC_WAIT_GROUP(kStage - 2);
                __syncthreads();
            }
        }
        __syncthreads();

        // rescale O
        static_assert(kWarpTileSeqLenP == 1);
        {
            float block_row_max_new_0 = lane_row_max_new[0][0];
            float block_row_max_new_1 = lane_row_max_new[0][1];
            float block_row_sum_new_0 = lane_row_sum_new[0][0];
            float block_row_sum_new_1 = lane_row_sum_new[0][1];

            float block_row_max_old_0 = lane_block_row_max_old[0][0];
            float block_row_max_old_1 = lane_block_row_max_old[0][1];

            block_row_max_new_0 = max(block_row_max_old_0, block_row_max_new_0);
            block_row_max_new_1 = max(block_row_max_old_1, block_row_max_new_1);

            block_row_max_old_0 = (tile_K_seqlen > 0 ? block_row_max_old_0 : block_row_max_new_0);
            block_row_max_old_1 = (tile_K_seqlen > 0 ? block_row_max_old_1 : block_row_max_new_1);

            float rescale_o_factor_0 = __expf(block_row_max_old_0 - block_row_max_new_0);
            float rescale_o_factor_1 = __expf(block_row_max_old_1 - block_row_max_new_1);

        #pragma unroll
            for (int j = 0; j < kWarpTileHeadDimV; j++) {
                half *t_hptr_O_0_1 = reinterpret_cast<half *>(&(R_D[0][j][0]));
                if constexpr(kOStorageAccFloat32) {
                    float *t_fptr_D_0_1 = reinterpret_cast<float *>(&(R_D[0][j][0]));
                    t_fptr_D_0_1[0] = __fmaf_rn(rescale_o_factor_0, t_fptr_D_0_1[0], __half2float(t_hptr_O_0_1[0]));
                    t_fptr_D_0_1[1] = __fmaf_rn(rescale_o_factor_0, t_fptr_D_0_1[1], __half2float(t_hptr_O_0_1[1]));
                    t_fptr_D_0_1[2] = __fmaf_rn(rescale_o_factor_1, t_fptr_D_0_1[2], __half2float(t_hptr_O_0_1[2]));
                    t_fptr_D_0_1[3] = __fmaf_rn(rescale_o_factor_1, t_fptr_D_0_1[3], __half2float(t_hptr_O_0_1[3]));
                } else {
                    half *t_hptr_D_0_1 = reinterpret_cast<half *>(&(R_D[0][j][0]));
                    t_hptr_D_0_1[0] = __float2half_rn(__fmaf_rn(rescale_o_factor_0, __half2float(t_hptr_O_0_1[0]), __half2float(t_hptr_D_0_1[0])));
                    t_hptr_D_0_1[1] = __float2half_rn(__fmaf_rn(rescale_o_factor_0, __half2float(t_hptr_O_0_1[1]), __half2float(t_hptr_D_0_1[1])));
                    t_hptr_D_0_1[2] = __float2half_rn(__fmaf_rn(rescale_o_factor_1, __half2float(t_hptr_O_0_1[2]), __half2float(t_hptr_D_0_1[2])));
                    t_hptr_D_0_1[3] = __float2half_rn(__fmaf_rn(rescale_o_factor_1, __half2float(t_hptr_O_0_1[3]), __half2float(t_hptr_D_0_1[3])));
                }
            }
            float block_row_sum_old_0 = lane_block_row_sum_old[0][0];
            float block_row_sum_old_1 = lane_block_row_sum_old[0][1];

            lane_block_row_sum_old[0][0] = (__fmaf_rn(rescale_o_factor_0, block_row_sum_old_0, block_row_sum_new_0));
            lane_block_row_sum_old[0][1] = (__fmaf_rn(rescale_o_factor_1, block_row_sum_old_1, block_row_sum_new_1));

            lane_block_row_max_old[0][0] = block_row_max_new_0;
            lane_block_row_max_old[0][1] = block_row_max_new_1;
        }
    }
    __syncthreads();

    static_assert(kWarpTileSeqLenP == 1);
    {
        float rescale_factor_0 = __frcp_rn(lane_block_row_sum_old[0][0]);
        float rescale_factor_1 = __frcp_rn(lane_block_row_sum_old[0][1]);
    #pragma unroll
        for (int j = 0; j < kWarpTileHeadDimV; ++j) { // 8, 16, 32, ...
        if constexpr (kOStorageAccFloat32) {
            float *t_fptr_D_0_1 = reinterpret_cast<float *>(&(R_D[0][j][0]));
            half *t_hptr_D_0_1 = reinterpret_cast<half *>(&(R_D[0][j][0]));
            t_hptr_D_0_1[0] = __float2half_rn(rescale_factor_0 * t_fptr_D_0_1[0]);
            t_hptr_D_0_1[1] = __float2half_rn(rescale_factor_0 * t_fptr_D_0_1[1]);
            t_hptr_D_0_1[2] = __float2half_rn(rescale_factor_1 * t_fptr_D_0_1[2]);
            t_hptr_D_0_1[3] = __float2half_rn(rescale_factor_1 * t_fptr_D_0_1[3]);
        } else {
            half *t_hptr_D_0_1 = reinterpret_cast<half *>(&(R_D[0][j][0]));
            t_hptr_D_0_1[0] =
                __float2half_rn(rescale_factor_0 * __half2float(t_hptr_D_0_1[0]));
            t_hptr_D_0_1[1] =
                __float2half_rn(rescale_factor_0 * __half2float(t_hptr_D_0_1[1]));
            t_hptr_D_0_1[2] =
                __float2half_rn(rescale_factor_1 * __half2float(t_hptr_D_0_1[2]));
            t_hptr_D_0_1[3] =
                __float2half_rn(rescale_factor_1 * __half2float(t_hptr_D_0_1[3]));
            }
        }
    }

    // Store O(D)
    static_assert(kWarpTileSeqLenP == 1);
    {
    #pragma unroll
        for (int j = 0; j < kWarpTileHeadDimV; ++j) { // 8
        uint32_t *t_uptr_Z_0 = reinterpret_cast<uint32_t *>(&(R_Q[0][0]));
        uint32_t *t_uptr_Z_1 = reinterpret_cast<uint32_t *>(&(R_K[0][0]));
        t_uptr_Z_0[0] = R_D[0][j][0];
        t_uptr_Z_1[0] = R_D[0][j][1];
        t_uptr_Z_0[1] = __shfl_sync((0xffffffff), R_D[0][j][0], lane_id + 1, 4);
        t_uptr_Z_0[2] = __shfl_sync((0xffffffff), R_D[0][j][0], lane_id + 2, 4);
        t_uptr_Z_0[3] = __shfl_sync((0xffffffff), R_D[0][j][0], lane_id + 3, 4);
        t_uptr_Z_1[1] = __shfl_sync((0xffffffff), R_D[0][j][1], lane_id + 1, 4);
        t_uptr_Z_1[2] = __shfl_sync((0xffffffff), R_D[0][j][1], lane_id + 2, 4);
        t_uptr_Z_1[3] = __shfl_sync((0xffffffff), R_D[0][j][1], lane_id + 3, 4);

        if (lane_id % 4 == 0) {
            int store_warp_regs_O_Br =
                warp_QP * (kMmaAtomM * kWarpTileSeqLenP) + 0 * kMmaAtomM;
            int store_lane_gmem_O_Br =
                O_tile_id * Br + store_warp_regs_O_Br + lane_id / 4; // 0~7
            int store_warp_regs_O_d =
                warp_KV * (kMmaAtomN * kWarpTileHeadDimV) + j * kMmaAtomN;
            int store_lane_gmem_O_d = store_warp_regs_O_d; // (0~3)*16+(0/8)
            int store_gmem_O_addr_0 =
                (O_gmem_offset + (store_lane_gmem_O_Br + 0) * kHeadDim +
                store_lane_gmem_O_d);
            int store_gmem_O_addr_1 =
                (O_gmem_offset + (store_lane_gmem_O_Br + 8) * kHeadDim +
                store_lane_gmem_O_d);
            LDST128BITS(O[store_gmem_O_addr_0]) = LDST128BITS(t_uptr_Z_0[0]);
            LDST128BITS(O[store_gmem_O_addr_1]) = LDST128BITS(t_uptr_Z_1[0]);
            }
        }
    }
}
template <const int kHeadDim, const int kStage>
void launch_flash_attn_mma_stages_split_q_tiling_qk(torch::Tensor Q,
                                                    torch::Tensor K,
                                                    torch::Tensor V,
                                                    torch::Tensor O) {
    constexpr int kMmaAtomM = 16;
    constexpr int kMmaAtomN = 8;
    constexpr int kMmaAtomK = 16;
    constexpr int kMmaTileSeqLenQ = (kHeadDim < 128) ? 4 : 8;
    constexpr int kMmaTileSeqLenK = 1;
    constexpr int kMmaTileSeqLenP = (kHeadDim < 128) ? 4 : 8;
    constexpr int kMmaTileHeadDimV = 1;
    constexpr int kWarpTileSeqLenQ = 1;
    constexpr int kWarpTileSeqLenK = (kHeadDim < 128) ? 8 : 16;
    constexpr int kWarpTileSeqLenP = 1;
    constexpr int kWarpTileHeadDimV =
        (kHeadDim / (kMmaAtomN * kMmaTileHeadDimV)); // (d=64)8,(d=128)16,32,....
    constexpr int Br =
        kMmaAtomM * kMmaTileSeqLenQ * kWarpTileSeqLenQ; // 16*4*1=64
    constexpr int Bc =
        kMmaAtomN * kMmaTileSeqLenK * kWarpTileSeqLenK; //  8*1*8=64
    constexpr int kNumThreads =
        WARP_SIZE * kMmaTileSeqLenQ * kMmaTileSeqLenK; // 32*4*1=128, num threads
    constexpr int kPadQ = 8;
    constexpr int kPadK = 8;
    constexpr int kPadV = 8; // 0.25~0.5M
    constexpr int kOStorageAccFloat32 = (kHeadDim < 256) ? 1 : 0;
    constexpr int QK_smem_size = (kStage * (Br * (kMmaAtomK + kPadQ)) +
                                    kStage * (Bc * (kMmaAtomK + kPadK)));
    constexpr int V_smem_size = (kStage * (kMmaAtomK * (kHeadDim + kPadV)));
    const int smem_max_size = max(QK_smem_size, V_smem_size) * sizeof(half);

    const int QKV_batch = Q.size(0);
    const int QKV_head = Q.size(1);
    const int QKV_seqlen = Q.size(2);      // QKV_seqlen
    assert(QKV_seqlen % max(Br, Bc) == 0); // multiple of max(Br, Bc)

    dim3 grid(div_ceil(QKV_seqlen, Br), QKV_batch * QKV_head);
    dim3 block(kNumThreads); // 4/8 warps per block

    cudaFuncSetAttribute(
        flash_attn_mma_stages_split_q_tiling_qk_kernel<
            kHeadDim, kMmaAtomM, kMmaAtomN, kMmaAtomK, kMmaTileSeqLenQ,
            kMmaTileSeqLenK, kMmaTileSeqLenP, kMmaTileHeadDimV, kWarpTileSeqLenQ,
            kWarpTileSeqLenK, kWarpTileSeqLenP, kWarpTileHeadDimV,
            kOStorageAccFloat32, kStage, kPadQ, kPadK, kPadV>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        98304);

    flash_attn_mma_stages_split_q_tiling_qk_kernel<
        kHeadDim, kMmaAtomM, kMmaAtomN, kMmaAtomK, kMmaTileSeqLenQ,
        kMmaTileSeqLenK, kMmaTileSeqLenP, kMmaTileHeadDimV, kWarpTileSeqLenQ,
        kWarpTileSeqLenK, kWarpTileSeqLenP, kWarpTileHeadDimV,
        kOStorageAccFloat32, kStage, kPadQ, kPadK, kPadV>
        <<<grid, block, smem_max_size>>>(reinterpret_cast<half *>(Q.data_ptr()),
                                        reinterpret_cast<half *>(K.data_ptr()),
                                        reinterpret_cast<half *>(V.data_ptr()),
                                        reinterpret_cast<half *>(O.data_ptr()),
                                        QKV_seqlen, QKV_head);
}

void flash_attn_mma_stages_split_q_tiling_qk(torch::Tensor Q, torch::Tensor K,
                                             torch::Tensor V, torch::Tensor O,
                                             int stages) {
    CHECK_TORCH_TENSOR_DTYPE(Q, torch::kHalf) // Q [B,H,N,D]
    CHECK_TORCH_TENSOR_DTYPE(K, torch::kHalf) // K [B,H,N,D]
    CHECK_TORCH_TENSOR_DTYPE(V, torch::kHalf) // V [B,H,N,D]
    CHECK_TORCH_TENSOR_DTYPE(O, torch::kHalf) // O [B,H,N,D]
    const int d = Q.size(3);                  // B, H, N, d

    if (stages > 1) {
        switch (d) {
        case 32:
        launch_flash_attn_mma_stages_split_q_tiling_qk<32, 2>(Q, K, V, O);
        break;
        case 64:
        launch_flash_attn_mma_stages_split_q_tiling_qk<64, 2>(Q, K, V, O);
        break;
        case 96:
        launch_flash_attn_mma_stages_split_q_tiling_qk<96, 2>(Q, K, V, O);
        break;
        case 128:
        launch_flash_attn_mma_stages_split_q_tiling_qk<128, 2>(Q, K, V, O);
        break;
        case 256:
        launch_flash_attn_mma_stages_split_q_tiling_qk<256, 2>(Q, K, V, O);
        break;
        case 512:
        launch_flash_attn_mma_stages_split_q_tiling_qk<512, 2>(Q, K, V, O);
        break;
        case 1024:
        launch_flash_attn_mma_stages_split_q_tiling_qk<1024, 2>(Q, K, V, O);
        break;
        default:
        throw std::runtime_error("headdim not support!");
        break;
        }
    } else {
        switch (d) {
        case 32:
        launch_flash_attn_mma_stages_split_q_tiling_qk<32, 1>(Q, K, V, O);
        break;
        case 64:
        launch_flash_attn_mma_stages_split_q_tiling_qk<64, 1>(Q, K, V, O);
        break;
        case 96:
        launch_flash_attn_mma_stages_split_q_tiling_qk<96, 1>(Q, K, V, O);
        break;
        case 128:
        launch_flash_attn_mma_stages_split_q_tiling_qk<128, 1>(Q, K, V, O);
        break;
        case 256:
        launch_flash_attn_mma_stages_split_q_tiling_qk<256, 1>(Q, K, V, O);
        break;
        case 512:
        launch_flash_attn_mma_stages_split_q_tiling_qk<512, 1>(Q, K, V, O);
        break;
        case 1024:
        launch_flash_attn_mma_stages_split_q_tiling_qk<1024, 1>(Q, K, V, O);
        break;
        default:
        throw std::runtime_error("headdim not support!");
        break;
        }
    }
}