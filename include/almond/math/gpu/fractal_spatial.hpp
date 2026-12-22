#pragma once

#include <array>
#include <cstdint>

#include "almond/math/fractals/march.hpp"

namespace almond::math::gpu::fractals
{
	struct SpatialInput
	{
		std::uint32_t id, family, limit, steps;
		std::array<float, 3> origin;
		float begin;
		std::array<float, 3> axis;
		float end;
		float power, factor, inner, outer, slice, bailout, tolerance, reserved;
		std::array<float, 4> julia;
		std::uint32_t refinements, padding[7]{};
	};
	struct SpatialOutput
	{
		std::uint32_t id, status, index, samples;
		std::array<float, 4> state;
		float stretch, estimate, t, distance;
		std::uint32_t refined, stop, result, version;
	};
	static_assert(sizeof(SpatialInput) == 128 && offsetof(SpatialInput, julia) == 80 && sizeof(SpatialOutput) == 64);
	inline auto pack_spatial(std::uint32_t id, const almond::math::fractals::SpatialField<float>& field,
	                         const geometry::Ray<float>& ray, almond::math::fractals::MarchOptions<float> opts)
		-> std::expected<SpatialInput, NumericError>
	{
		const auto& m = field.map;
		const auto p = ray.origin().coordinates(), d = ray.axis().direction().coordinates();
		const auto q = m.julia.coefficients();
		if (almond::math::fractals::March<float>::start(opts).stop == almond::math::fractals::RayStop::invalid ||
		    unsigned(m.family) > 6 || !std::isfinite(m.power) || m.power <= 1 || !std::isfinite(m.factor) ||
		    !std::isfinite(m.slice) || !(m.outer >= m.inner && m.inner > 0) || !std::isfinite(m.outer) ||
		    !linalg::is_finite(m.julia) || !(field.bailout > 1) || !std::isfinite(field.bailout))
			return std::unexpected(NumericError::invalid_argument);
		return SpatialInput{id,
		                    unsigned(m.family),
		                    field.limit,
		                    opts.steps,
		                    {p[0], p[1], p[2]},
		                    opts.begin,
		                    {d[0], d[1], d[2]},
		                    opts.end,
		                    m.power,
		                    m.factor,
		                    m.inner,
		                    m.outer,
		                    m.slice,
		                    field.bailout,
		                    opts.tolerance,
		                    0,
		                    {q[0], q[1], q[2], q[3]},
		                    opts.refinements};
	}
} // namespace almond::math::gpu::fractals
