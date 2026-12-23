#pragma once
#include <cstdint>

// ---- g 轴 tile: 一次预计算 beta 相位的 group 数 ----
inline constexpr int H_TILE_G_R1 = 256; // host: 按 beta tile 分配堆缓冲 + OMP 批循环
inline constexpr int H_TILE_G_R2 = 128;
inline constexpr int H_TILE_G_R3 = 1;

// ---- rank>=3 相位容量上限 ----
inline constexpr int H_MAX_RANK = 130;
template <typename Tv>
inline constexpr int H_TILE_B_0 = (sizeof(Tv) > 8) ? (1 << 15) : (1 << 16); // rank>=3: c64=32768, f64=65536
																			// (无共享内存约束, 取大值)
template <typename Tv>
inline constexpr int H_TILE_B_1 = (sizeof(Tv) > 8) ? (1 << 15) : (1 << 16); // rank1/2: 同值 (CPU 无 rank 预算约束)
template <int Rank, typename Tv>
inline constexpr int H_TILE_B_RANK = (Rank == 0) ? H_TILE_B_0<Tv> : H_TILE_B_1<Tv>;
