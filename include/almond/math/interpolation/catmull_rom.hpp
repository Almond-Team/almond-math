#pragma once
#include "almond/math/geometry/interpolation.hpp"
#include "almond/math/interpolation/nodes.hpp"
namespace almond::math::interpolation
{
	enum class Parameterization
	{
		uniform,
		chordal,
		centripetal
	};
	template <detail::SupportedCoefficient T, class F>
	struct PathSample
	{
		geometry::Point<T, F> point;
		geometry::Displacement<T, F> derivative, second;
		T extent;
	};

	/// The input is normalized to [0,1]. Derivatives refer to the physical knot parameter.
	template <detail::SupportedCoefficient T, class F>
	[[nodiscard]] auto catmull_rom(geometry::Point<T, F> a, geometry::Point<T, F> b, geometry::Point<T, F> c,
	                               geometry::Point<T, F> d, std::type_identity_t<T> t, Parameterization mode)
		-> Result<PathSample<T, F>>
	{
		if (!std::isfinite(t) || t < 0 || t > 1)
			return std::unexpected(NumericError::invalid_argument);
		auto ab = (b - a).coordinates(), bc = (c - b).coordinates(), cd = (d - c).coordinates();
		auto step = [&](const auto& v)
		{
			if (mode == Parameterization::uniform)
				return T{1};
			auto n = linalg::length(v);
			return mode == Parameterization::chordal ? n : std::sqrt(n);
		};
		const auto l = step(ab), h = step(bc), r = step(cd);
		if (!std::isfinite(l + h + r))
			return std::unexpected(NumericError::non_finite);
		if (!l || !h || !r)
			return std::unexpected(NumericError::degenerate);
		auto v0 = scale(ab, h / (l + h) / l) + scale(bc, l / (l + h) / h);
		auto v1 = scale(bc, r / (h + r) / h) + scale(cd, h / (h + r) / r);
		auto linear = scale(v0, h), end = scale(v1, h);
		auto square = scale(bc, T{3}) - scale(linear, T{2}) - end;
		auto cube = linear + end - scale(bc, T{2});
		auto offset = scale(linear + scale(square + scale(cube, t), t), t);
		auto point = t == 0 ? b : t == 1 ? c : b + geometry::Displacement<T, F>{offset};
		if (mode == Parameterization::uniform)
		{
			auto legacy = geometry::catmull_rom(a, b, c, d, t);
			if (!legacy)
				return std::unexpected(legacy.error());
			point = *legacy;
		}
		auto velocity = t == 0 ? v0 :
		                t == 1 ? v1 :
		                         scale(linear + scale(square, 2 * t) + scale(cube, 3 * t * t), T{1} / h);
		auto acceleration = scale(scale(square, T{2}) + scale(cube, 6 * t), T{1} / h / h);
		if (!detail::finite(point.coordinates()) || !detail::finite(velocity) || !detail::finite(acceleration))
			return std::unexpected(NumericError::out_of_range);
		return PathSample<T, F>{point, geometry::Displacement<T, F>{velocity},
		                        geometry::Displacement<T, F>{acceleration}, h};
	}
} // namespace almond::math::interpolation
