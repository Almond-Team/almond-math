#pragma once
#include "almond/math/batch/numeric.hpp"

namespace almond::math::batch::detail
{
	// Replay the same path outside the timed run. No counter updates in the normal instantiations.
	struct Observation
	{
		std::size_t blocks{}, mixed{}, scalar{}, special{};
	};
	void observe_avx(std::span<const float>, std::span<float>, Observation&) noexcept;
	auto observe(StridedSpan<const float>, StridedSpan<float>, numeric::RsqrtPolicy, RsqrtDispatch) noexcept
		-> Observation;
} // namespace almond::math::batch::detail
