#include <cuda_runtime.h>
#include <cstdint>
#include <cstdlib>

#include "cute/tensor.hpp"
#include "cutlass/cutlass.h"
#include "cutlass/numeric_types.h"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/epilogue/fusion/sm90_callbacks_tma_warpspecialized.hpp"
#include "cutlass/util/packed_stride.hpp"

using namespace cute;
using ElementA = cutlass::float_e4m3_t;
using ElementB = cutlass::float_e4m3_t;
using ElementD = cutlass::half_t;
using ElementC = cutlass::half_t;
using ElementCompute = float;
using ElementAccumulator = float;
using LayoutA = cutlass::layout::RowMajor;
using LayoutB = cutlass::layout::ColumnMajor;
using LayoutC = cutlass::layout::RowMajor;
using LayoutD = cutlass::layout::RowMajor;
constexpr int AlignmentA = 16;
constexpr int AlignmentB = 16;
constexpr int AlignmentC = 8;
constexpr int AlignmentD = 8;
using ArchTag = cutlass::arch::Sm90;
using OperatorClass = cutlass::arch::OpClassTensorOp;
using TileShape = Shape<_128, _128, _128>;
using ClusterShape = Shape<_1, _2, _1>;
using EpilogueTile = cutlass::epilogue::collective::EpilogueTileAuto;
using KernelSchedule = cutlass::gemm::KernelTmaWarpSpecializedCooperative;
using EpilogueSchedule = cutlass::epilogue::TmaWarpSpecializedCooperative;

using RowScale = cutlass::epilogue::fusion::Sm90ColBroadcast<
    0, TileShape, float, float, Stride<_1, _0, int64_t>, 1>;
using ColScale = cutlass::epilogue::fusion::Sm90RowBroadcast<
    0, TileShape, float, float, Stride<_0, _1, int64_t>, 1>;
using ColBias = cutlass::epilogue::fusion::Sm90RowBroadcast<
    0, TileShape, cutlass::half_t, float, Stride<_0, _1, int64_t>, 8>;
using ScaleProduct = cutlass::epilogue::fusion::Sm90EVT<
    cutlass::epilogue::fusion::Sm90Compute<cutlass::multiplies, float, float,
        cutlass::FloatRoundStyle::round_to_nearest>,
    RowScale, ColScale>;
using ScaledAcc = cutlass::epilogue::fusion::Sm90EVT<
    cutlass::epilogue::fusion::Sm90Compute<cutlass::multiplies, float, float,
        cutlass::FloatRoundStyle::round_to_nearest>,
    ScaleProduct, cutlass::epilogue::fusion::Sm90AccFetch>;
using AddBias = cutlass::epilogue::fusion::Sm90EVT<
    cutlass::epilogue::fusion::Sm90Compute<cutlass::plus, float, float,
        cutlass::FloatRoundStyle::round_to_nearest>,
    ScaledAcc, ColBias>;
using FusionOperation = cutlass::epilogue::fusion::Sm90EVT<
    cutlass::epilogue::fusion::Sm90Compute<
        cutlass::epilogue::thread::Identity, ElementD, float,
        cutlass::FloatRoundStyle::round_to_nearest>,
    AddBias>;
using FusionOperationGelu = cutlass::epilogue::fusion::Sm90EVT<
    cutlass::epilogue::fusion::Sm90Compute<
        cutlass::epilogue::thread::GELU_taylor, ElementD, float,
        cutlass::FloatRoundStyle::round_to_nearest>,
    AddBias>;

using CollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
    ArchTag, OperatorClass, TileShape, ClusterShape, EpilogueTile,
    ElementAccumulator, ElementCompute, ElementC, LayoutC, AlignmentC,
    ElementD, LayoutD, AlignmentD, EpilogueSchedule, FusionOperation>::CollectiveOp;
using CollectiveMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
    ArchTag, OperatorClass, ElementA, LayoutA, AlignmentA,
    ElementB, LayoutB, AlignmentB, ElementAccumulator, TileShape, ClusterShape,
    cutlass::gemm::collective::StageCountAutoCarveout<
        static_cast<int>(sizeof(typename CollectiveEpilogue::SharedStorage))>,
    KernelSchedule>::CollectiveOp;
using GemmKernel = cutlass::gemm::kernel::GemmUniversal<
    Shape<int, int, int, int>, CollectiveMainloop, CollectiveEpilogue>;
using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;
using CollectiveEpilogueGelu = typename cutlass::epilogue::collective::CollectiveBuilder<
    ArchTag, OperatorClass, TileShape, ClusterShape, EpilogueTile,
    ElementAccumulator, ElementCompute, ElementC, LayoutC, AlignmentC,
    ElementD, LayoutD, AlignmentD, EpilogueSchedule, FusionOperationGelu>::CollectiveOp;
using CollectiveMainloopGelu = typename cutlass::gemm::collective::CollectiveBuilder<
    ArchTag, OperatorClass, ElementA, LayoutA, AlignmentA,
    ElementB, LayoutB, AlignmentB, ElementAccumulator, TileShape, ClusterShape,
    cutlass::gemm::collective::StageCountAutoCarveout<
        static_cast<int>(sizeof(typename CollectiveEpilogueGelu::SharedStorage))>,
    KernelSchedule>::CollectiveOp;
using GemmKernelGelu = cutlass::gemm::kernel::GemmUniversal<
    Shape<int, int, int, int>, CollectiveMainloopGelu, CollectiveEpilogueGelu>;
using GemmGelu = cutlass::gemm::device::GemmUniversalAdapter<GemmKernelGelu>;

template <class GemmType, class GemmKernelType, class FusionType>
int launch_cutlass_fp8(
    const void *x, const void *weight_col_major, void *output,
    const float *row_scale, const float *col_scale, const void *bias,
    int m, int n, int k, void *stream_ptr, void *workspace,
    size_t workspace_bytes) {
#if defined(CUTLASS_ARCH_MMA_SM90_SUPPORTED)
  if (!x || !weight_col_major || !output || !row_scale || !col_scale || !bias ||
      m <= 0 || n <= 0 || k <= 0) return int(cutlass::Status::kErrorInvalidProblem);
  auto shape = make_shape(m, n, k, 1);
  using StrideA = typename GemmKernelType::StrideA;
  using StrideB = typename GemmKernelType::StrideB;
  using StrideC = typename GemmKernelType::StrideC;
  using StrideD = typename GemmKernelType::StrideD;
  auto stride_a = cutlass::make_cute_packed_stride(StrideA{}, make_shape(m, k, 1));
  auto stride_b = cutlass::make_cute_packed_stride(StrideB{}, make_shape(n, k, 1));
  auto stride_c = cutlass::make_cute_packed_stride(StrideC{}, make_shape(m, n, 1));
  auto stride_d = cutlass::make_cute_packed_stride(StrideD{}, make_shape(m, n, 1));
  RowScale::Arguments row_args{row_scale, 0.0f, {_1{}, _0{}, 0}};
  ColScale::Arguments col_args{col_scale, 0.0f, {_0{}, _1{}, 0}};
  ColBias::Arguments bias_args{
      static_cast<ElementD const *>(bias), ElementD(0), {_0{}, _1{}, 0}};
  ScaleProduct::Arguments scale_args{row_args, col_args, {}};
  ScaledAcc::Arguments scaled_acc_args{scale_args, {}, {}};
  AddBias::Arguments add_bias_args{scaled_acc_args, bias_args, {}};
  typename FusionType::Arguments fusion_args{add_bias_args, {}};
  typename GemmType::Arguments arguments{
      cutlass::gemm::GemmUniversalMode::kGemm,
      shape,
      {static_cast<ElementA const *>(x), stride_a,
       static_cast<ElementB const *>(weight_col_major), stride_b},
      {
          fusion_args,
          nullptr, stride_c,
          static_cast<ElementD *>(output), stride_d
      }
  };
  using RasterOrder = cutlass::gemm::kernel::detail::
      PersistentTileSchedulerSm90Params::RasterOrderOptions;
  if (const char *raster = std::getenv("TEI_CANDLE_FP8_CUTLASS_RASTER")) {
    if (raster[0] == 'm' || raster[0] == 'M')
      arguments.scheduler.raster_order = RasterOrder::AlongM;
    else if (raster[0] == 'n' || raster[0] == 'N')
      arguments.scheduler.raster_order = RasterOrder::AlongN;
  }
  if (const char *swizzle = std::getenv("TEI_CANDLE_FP8_CUTLASS_SWIZZLE"))
    arguments.scheduler.max_swizzle_size = std::atoi(swizzle);
  const size_t required = GemmType::get_workspace_size(arguments);
  if (required > workspace_bytes) return int(cutlass::Status::kErrorWorkspaceNull);
  GemmType gemm;
  auto status = gemm.can_implement(arguments);
  if (status != cutlass::Status::kSuccess) return int(status);
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  status = gemm.initialize(arguments, workspace, stream);
  if (status != cutlass::Status::kSuccess) return int(status);
  return int(gemm.run(stream));
#else
  return int(cutlass::Status::kErrorNotSupported);
#endif
}

extern "C" int candle_cutlass_fp8_linear_bias_f16(
    const void *x, const void *weight_col_major, void *output,
    const float *row_scale, const float *col_scale, const void *bias,
    int m, int n, int k, void *stream_ptr, void *workspace,
    size_t workspace_bytes) {
  return launch_cutlass_fp8<Gemm, GemmKernel, FusionOperation>(
      x, weight_col_major, output, row_scale, col_scale, bias,
      m, n, k, stream_ptr, workspace, workspace_bytes);
}

extern "C" int candle_cutlass_fp8_linear_gelu_bias_f16(
    const void *x, const void *weight_col_major, void *output,
    const float *row_scale, const float *col_scale, const void *bias,
    int m, int n, int k, void *stream_ptr, void *workspace,
    size_t workspace_bytes) {
  return launch_cutlass_fp8<GemmGelu, GemmKernelGelu, FusionOperationGelu>(
      x, weight_col_major, output, row_scale, col_scale, bias,
      m, n, k, stream_ptr, workspace, workspace_bytes);
}
