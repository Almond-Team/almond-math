#pragma once

#include <numbers>

#include "almond/math/fractals/differential.hpp"
#include "almond/math/geometry/rectangular_frame.hpp"

namespace almond::math::fractals
{
	template <class T>
	struct QuadraticInputs
	{
		numbers::Complex<T> z, c, dz, dc;
		bool parameter_plane{};
		template <class Observer = dynamics::Unobserved>
		[[nodiscard]] auto orbit(dynamics::StepIndex limit, Observer observer = {}) const
		{
			if (parameter_plane)
				return power_orbit(PowerMap::mandelbrot, c, limit, numbers::Complex<T>{}, 2, std::move(observer));
			return power_orbit(PowerMap::julia, z, limit, c, 2, std::move(observer));
		}
		[[nodiscard]] auto differential(dynamics::StepIndex count) const -> Variation<T>
		{
			const Operation<T> map{Power<T>{PowerMap::julia, c}};
			Variation<T> v{Memory<T>{z}, Memory<T>{dz}};
			for (dynamics::StepIndex i = 0; i < count && v.value && v.tangent; ++i)
				v = variation(map, *v.value, *v.tangent, dc);
			return v;
		}
	};

	template <class T>
	[[nodiscard]] auto julibrot_plane(numbers::Complex<T> center, T angle)
		-> std::expected<geometry::RectangularFrame<T, 4, 2>, NumericError>
	{
		constexpr T half = std::numbers::pi_v<T> / 2;
		if (!(angle >= 0 && angle <= half))
			return std::unexpected(NumericError::invalid_argument);
		const auto a = angle == half ? T{1} : std::sin(angle);
		const auto b = angle == half ? T{} : std::cos(angle);
		const geometry::Point<T, void, 4> origin{linalg::make_vec(T{}, T{}, center.real, center.imaginary)};
		return geometry::RectangularFrame<T, 4, 2>::make(
			origin, {linalg::make_vec(a, T{}, b, T{}), linalg::make_vec(T{}, a, T{}, b)});
	}

	/// Embedding order is (Re z0, Im z0, Re c, Im c). Only the point receives the origin.
	template <class T, std::size_t K, class A, class B>
	[[nodiscard]] auto julibrot(const geometry::RectangularFrame<T, 4, K, A, B>& frame, geometry::Point<T, B, K> input,
	                            std::type_identity_t<geometry::Displacement<T, B, K>> direction = {})
		-> std::expected<QuadraticInputs<T>, NumericError>
	{
		auto value = frame.embed(input);
		auto tangent = frame.embed(direction);
		if (!value || !tangent)
			return std::unexpected(!value ? value.error() : tangent.error());
		const auto& x = value->coordinates();
		const auto& d = tangent->coordinates();
		bool parameter = x[0] == 0 && x[1] == 0;
		for (std::size_t j = 0; j < K; ++j)
			parameter &= frame.embedding()(0, j) == 0 && frame.embedding()(1, j) == 0;
		return QuadraticInputs<T>{{x[0], x[1]}, {x[2], x[3]}, {d[0], d[1]}, {d[2], d[3]}, parameter};
	}
} // namespace almond::math::fractals
