#pragma once

#include <span>

#include "almond/math/batch/detail/kernel.hpp"
#include "almond/math/numeric.hpp"
#include "almond/math/storage/strided_span.hpp"

namespace almond::math::batch
{
	enum class RsqrtBackend
	{
		precise,
		portable,
		sse,
		avx,
	};

	enum class RsqrtDispatch
	{
		automatic,
		portable_only,
		sse_only,
	};

	[[nodiscard]] auto rsqrt_backend(numeric::RsqrtPolicy policy,
	                                 RsqrtDispatch dispatch = RsqrtDispatch::automatic) noexcept -> RsqrtBackend;

	/// Exact in-place is allowed. Partial overlaps and mismatched lengths fail before writing.
	[[nodiscard]] auto rsqrt(StridedSpan<const float> input, StridedSpan<float> output,
	                         numeric::RsqrtPolicy policy = numeric::RsqrtPolicy::precise,
	                         RsqrtDispatch dispatch = RsqrtDispatch::automatic) noexcept
		-> std::expected<void, BatchError>;

	[[nodiscard]] auto rsqrt(StridedSpan<const double> input, StridedSpan<double> output) noexcept
		-> std::expected<void, BatchError>;

	/// Output may exactly alias either value input. Output may not overlap the mask.
	template <almond::math::detail::SupportedCoefficient T>
	[[nodiscard]] auto select(StridedSpan<const bool> mask, StridedSpan<const T> yes, StridedSpan<const T> no,
	                          StridedSpan<T> output) noexcept -> std::expected<void, BatchError>;

	namespace detail
	{
		/// The caller checks lengths and either identical or disjoint storage.
		void contiguous_rsqrt(std::span<const float> input, std::span<float> output, RsqrtBackend backend) noexcept;
		void avx_rsqrt(std::span<const float> input, std::span<float> output) noexcept;
	} // namespace detail
} // namespace almond::math::batch
