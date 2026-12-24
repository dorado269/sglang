#pragma once

#include <sgl_kernel/runtime.cuh>

#include "hicache.cuh"
#include <algorithm>
#include <cstdint>

namespace sglang {

constexpr int kBlockSize = 1024;

constexpr int kBytesPerThreadPerStep = 16;
constexpr int kBytesPerBlockPerStep = kBlockSize * kBytesPerThreadPerStep;

struct MambaTransferParams {
  const char* __restrict__ src_base;
  char* __restrict__ dst_base;

  const uintptr_t* __restrict__ layer_ptrs;
  const int64_t* __restrict__ src_indices;
  const int64_t* __restrict__ dst_indices;
  int64_t item_size;
  int64_t src_layout_dim;
  int64_t dst_layout_dim;
  int64_t layer_id;
  int64_t num_items;
  int64_t num_layers;
  // Bytes of an item that one block copies in a row; a block takes segments of
  // items (and layers) in turn. A multiple of kBytesPerBlockPerStep, or item_size.
  int64_t segment_size;
  int64_t num_segments;
};

/// \brief Copy bytes [begin, segment_end) of an item, kBytesPerBlockPerStep in flight
/// at a time and the next step's loads issued before this step's stores.
__device__ inline void copy_mamba_segment(
    const char* src, char* dst, const int64_t begin, const int64_t segment_end, const int64_t item_size) {
  const int64_t end = segment_end < item_size ? segment_end : item_size;
  const int64_t base = begin + static_cast<int64_t>(threadIdx.x) * kBytesPerThreadPerStep;
  if (base >= end) return;
  uint4 v_cur = device::details::load_nc(reinterpret_cast<const uint4*>(src + base));
  int64_t off;
  for (off = base + kBytesPerBlockPerStep; off < end; off += kBytesPerBlockPerStep) {
    uint4 v_next = device::details::load_nc(reinterpret_cast<const uint4*>(src + off));
    device::details::store_nc(reinterpret_cast<uint4*>(dst + off - kBytesPerBlockPerStep), v_cur);
    v_cur = v_next;
  }
  device::details::store_nc(reinterpret_cast<uint4*>(dst + off - kBytesPerBlockPerStep), v_cur);
}

__global__
__launch_bounds__(kBlockSize, 1) void transfer_mamba_load_kernel(const __grid_constant__ MambaTransferParams params) {
  const int64_t total_work = params.num_items * params.num_segments;

  for (int64_t work_id = static_cast<int64_t>(blockIdx.x); work_id < total_work; work_id += gridDim.x) {
    const int64_t item_id = work_id / params.num_segments;
    const int64_t begin = work_id % params.num_segments * params.segment_size;

    const int64_t src_page = params.src_indices[item_id];
    const int64_t dst_page = params.dst_indices[item_id];

    const char* src = params.src_base + src_page * params.src_layout_dim + params.layer_id * params.item_size;
    char* dst = params.dst_base + dst_page * params.item_size;

    copy_mamba_segment(src, dst, begin, begin + params.segment_size, params.item_size);
  }
}

__global__
__launch_bounds__(kBlockSize, 1) void transfer_mamba_backup_kernel(const __grid_constant__ MambaTransferParams params) {
  const int64_t total_work = params.num_items * params.num_layers * params.num_segments;

  for (int64_t work_id = static_cast<int64_t>(blockIdx.x); work_id < total_work; work_id += gridDim.x) {
    const int64_t begin = work_id % params.num_segments * params.segment_size;
    const int64_t layer_id = work_id / params.num_segments % params.num_layers;
    const int64_t item_id = work_id / params.num_segments / params.num_layers;

    const int64_t src_page = params.src_indices[item_id];
    const int64_t dst_page = params.dst_indices[item_id];

    const char* src = reinterpret_cast<const char*>(params.layer_ptrs[layer_id]) + src_page * params.item_size;
    char* dst = params.dst_base + dst_page * params.dst_layout_dim + layer_id * params.item_size;

    copy_mamba_segment(src, dst, begin, begin + params.segment_size, params.item_size);
  }
}

/// \tparam kBlockQuota Most blocks of one launch.
/// \tparam kSegmentSize Segment bytes (MambaTransferParams::segment_size); 0 leaves
/// an item to one block.
template <int64_t kBlockQuota, int64_t kSegmentSize>
struct TransferMambaKernel {
  static_assert(kSegmentSize % kBytesPerBlockPerStep == 0, "a segment is a whole number of steps");

  static int64_t segment_size(const int64_t item_size) { return kSegmentSize == 0 ? item_size : kSegmentSize; }
  static int64_t num_segments(const int64_t item_size) {
    return (item_size + segment_size(item_size) - 1) / segment_size(item_size);
  }
  static dim3 grid(const int64_t total_work) { return dim3(static_cast<int>(std::min(kBlockQuota, total_work))); }

  // Load: page_first -> layer_first (single layer at a time)
  static void run_pf_lf(
      const tvm::ffi::TensorView src,
      const tvm::ffi::TensorView dst,
      const tvm::ffi::TensorView src_indices,
      const tvm::ffi::TensorView dst_indices,
      const int64_t layer_id,
      const int64_t item_size,
      const int64_t src_layout_dim) {
    using namespace host;

    auto L = SymbolicSize{"num_indices"};
    auto device_ = SymbolicDevice{};

    TensorMatcher({L})  //
        .with_dtype<int64_t>()
        .with_device<kDLGPU>(device_)
        .verify(src_indices)
        .verify(dst_indices);

    RuntimeCheck(item_size > 0, "transfer_mamba: item_size must be positive");
    RuntimeCheck(item_size % 16 == 0, "transfer_mamba: item_size must be 16-byte aligned (uint4)");
    const auto num_items = L.unwrap();
    if (num_items == 0) return;

    const auto device = device_.unwrap();
    const auto params = MambaTransferParams{
        .src_base = static_cast<const char*>(runtime::get_device_accessible_ptr(src)),
        .dst_base = static_cast<char*>(runtime::get_device_accessible_ptr(dst)),
        .layer_ptrs = nullptr,
        .src_indices = static_cast<const int64_t*>(src_indices.data_ptr()),
        .dst_indices = static_cast<const int64_t*>(dst_indices.data_ptr()),
        .item_size = item_size,
        .src_layout_dim = src_layout_dim,
        .dst_layout_dim = 0,
        .layer_id = layer_id,
        .num_items = num_items,
        .num_layers = 1,
        .segment_size = segment_size(item_size),
        .num_segments = num_segments(item_size),
    };

    LaunchKernel(grid(num_items * params.num_segments), kBlockSize, device)(transfer_mamba_load_kernel, params);
  }

  // Backup: layer_first -> page_first (all layers at once)
  static void run_lf_pf(
      const tvm::ffi::TensorView src_ptrs,
      const tvm::ffi::TensorView dst,
      const tvm::ffi::TensorView src_indices,
      const tvm::ffi::TensorView dst_indices,
      const int64_t item_size,
      const int64_t dst_layout_dim,
      const int64_t num_layers) {
    using namespace host;

    auto L = SymbolicSize{"num_indices"};
    auto device_ = SymbolicDevice{};

    TensorMatcher({L})  //
        .with_dtype<int64_t>()
        .with_device<kDLGPU>(device_)
        .verify(src_indices)
        .verify(dst_indices);
    // src_ptrs is a 1D tensor of device pointers (uint64) on CUDA
    TensorMatcher({static_cast<int64_t>(num_layers)})  //
        .with_dtype<uint64_t>()
        .with_device<kDLGPU>(device_)
        .verify(src_ptrs);

    RuntimeCheck(item_size > 0, "transfer_mamba: item_size must be positive");
    RuntimeCheck(item_size % 16 == 0, "transfer_mamba: item_size must be 16-byte aligned (uint4)");
    RuntimeCheck(num_layers > 0, "transfer_mamba: num_layers must be positive");
    const auto num_items = L.unwrap();
    if (num_items == 0) return;

    const auto device = device_.unwrap();
    const auto params = MambaTransferParams{
        .src_base = nullptr,
        .dst_base = static_cast<char*>(runtime::get_device_accessible_ptr(dst)),
        .layer_ptrs = static_cast<const uintptr_t*>(src_ptrs.data_ptr()),
        .src_indices = static_cast<const int64_t*>(src_indices.data_ptr()),
        .dst_indices = static_cast<const int64_t*>(dst_indices.data_ptr()),
        .item_size = item_size,
        .src_layout_dim = 0,
        .dst_layout_dim = dst_layout_dim,
        .layer_id = 0,
        .num_items = num_items,
        .num_layers = num_layers,
        .segment_size = segment_size(item_size),
        .num_segments = num_segments(item_size),
    };

    LaunchKernel(grid(num_items * num_layers * params.num_segments), kBlockSize, device)(
        transfer_mamba_backup_kernel, params);
  }
};

}  // namespace sglang
