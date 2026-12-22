#pragma once

#include "almond/math/fractals/fold.hpp"
#include "almond/math/linalg/quaternion.hpp"

namespace almond::math::fractals
{
	enum class Family3
	{
		mandelbulb,
		mandelbox,
		amazing_box,
		quaternion_julia,
		kaleidoscope,
		apollonian,
		hybrid
	};

	template <class T>
	struct SpatialState
	{
		linalg::Vec3<T> xyz;
		T w{}, stretch = 1;
		[[nodiscard]] auto radius() const -> T
		{
			return std::hypot(std::hypot(xyz[0], xyz[1]), std::hypot(xyz[2], w));
		}
	};
	template <class T>
	struct SpatialMap
	{
		using V = linalg::Vec3<T>;
		using S = SpatialState<T>;
		Family3 family;
		T power = 8, factor = 2, inner = T{.5}, outer = 1, slice = 0;
		linalg::Quat<T> julia{T{-.4}, T{.2}, T{.3}, T{-.2}};
		[[nodiscard]] auto start(V x) const -> S
		{
			return {x, family == Family3::quaternion_julia ? slice : T{}};
		}
		[[nodiscard]] auto step(S s, V seed, unsigned index) const -> std::expected<S, NumericError>
		{
			using enum Family3;
			using F = Fold<T>;
			const auto op = family == hybrid ? (index % 2 ? mandelbox : mandelbulb) : family;
			const auto r = s.radius();
			auto& x = s.xyz;
			if (!std::isfinite(r) || !detail::finite(seed) || !std::isfinite(s.stretch))
				return std::unexpected(NumericError::non_finite);
			if (!(power > 1) || !std::isfinite(power) || !std::isfinite(factor) || !(outer >= inner && inner > 0) ||
			    !std::isfinite(outer))
				return std::unexpected(NumericError::invalid_argument);
			switch (op)
			{
				case mandelbulb:
					{
						const auto a = F{Transform3::angles, power, power}(x);
						if (!a)
							return std::unexpected(a.error());
						const auto p = F{Transform3::radial, power}(*a);
						if (!p)
							return std::unexpected(p.error());
						s.stretch = power * std::pow(r, power - 1) * s.stretch + 1;
						x = *p + seed;
						break;
					}
				case mandelbox:
				case amazing_box:
					{
						if (op == amazing_box)
						{
							for (unsigned i = 0; i < 3; ++i)
								x[i] = std::abs(x[i]);
							std::swap(x[0], x[2]);
						}
						x = F{Transform3::box}(x).value();
						const auto ratio = outer / std::clamp(linalg::length(x), inner, outer);
						auto folded = F{Transform3::sphere, inner, outer}(x);
						if (!folded)
							return std::unexpected(folded.error());
						x = scale(*folded, factor) + seed;
						s.stretch = std::abs(factor) * ratio * ratio * s.stretch + 1;
						break;
					}
				case quaternion_julia:
					{
						const linalg::Quat<T> q{s.w, x};
						const auto value = q * q + julia;
						x = value.imaginary();
						s.w = value.real();
						s.stretch = 2 * r * s.stretch;
						break;
					}
				case kaleidoscope:
					{
						for (auto ij : {std::pair{0, 1}, std::pair{0, 2}, std::pair{1, 2}})
						{
							auto& a = x[ij.first];
							auto& b = x[ij.second];
							if (a + b < 0)
							{
								const T tmp = a;
								a = -b;
								b = -tmp;
							}
						}
						for (unsigned k = 0; k < 3; ++k)
							x[k] = factor * x[k] - (factor - 1);
						s.stretch *= std::abs(factor);
						break;
					}
				case apollonian:
					{
						for (unsigned k = 0; k < 3; ++k)
							x[k] -= T{2} * std::floor((x[k] + 1) / T{2});
						const T squared = linalg::dot(x, x);
						if (!squared)
							return std::unexpected(NumericError::singular);
						const auto multiplier = factor / squared;
						x = scale(x, multiplier);
						s.stretch *= std::abs(multiplier);
						break;
					}
				default:
					return std::unexpected(NumericError::invalid_argument);
			}
			if (!std::isfinite(s.radius()) || !std::isfinite(s.stretch))
				return std::unexpected(NumericError::out_of_range);
			return s;
		}

		struct Probe
		{
			S state;
			unsigned steps;
			T estimate;
		};
		[[nodiscard]] auto probe(V point, unsigned limit, T bailout = T{8}) const -> std::expected<Probe, NumericError>
		{
			if (!(bailout > 1) || !std::isfinite(bailout))
				return std::unexpected(NumericError::invalid_argument);
			auto value = start(point);
			T radius = value.radius();
			if (!std::isfinite(radius))
				return std::unexpected(NumericError::non_finite);
			unsigned k = 0;
			while (k < limit && radius <= bailout)
			{
				auto next = step(value, point, k);
				if (!next)
					return std::unexpected(next.error());
				value = *next;
				radius = value.radius();
				++k;
			}
			const auto size = std::max(value.stretch, std::numeric_limits<T>::epsilon());
			T estimate = (radius - 1) / size;
			if (family == Family3::mandelbulb || family == Family3::quaternion_julia)
				estimate = radius == 0 ? T{} : T{.5} * radius * std::log(radius) / size;
			if (!std::isfinite(estimate))
				return std::unexpected(NumericError::out_of_range);
			return Probe{value, k, estimate};
		}
	};
} // namespace almond::math::fractals
