#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <span>

#include "almond/math/linalg/givens.hpp"
#include "almond/math/linalg/vector_ops.hpp"

namespace almond::math::fractals
{
	enum class Transform3
	{
		box,
		sphere,
		plane,
		inversion,
		rotation,
		permutation,
		radial,
		angles,
		scale,
		translation
	};
	template <class T>
	struct Fold
	{
		using V = linalg::Vec3<T>;
		Transform3 kind;
		T a = 1, b = 1;
		V axis{};
		std::array<unsigned, 3> order{0, 1, 2};
		[[nodiscard]] auto operator()(V x) const -> std::expected<V, NumericError>
		{
			using enum Transform3;
			constexpr auto invalid = std::unexpected(NumericError::invalid_argument);
			if (!detail::finite(x) || !detail::finite(axis) || !std::isfinite(a) || !std::isfinite(b))
				return std::unexpected(NumericError::non_finite);
			switch (kind)
			{
				case box:
					if (a <= 0)
						return invalid;
					for (unsigned i = 0; i < 3; ++i)
						x[i] = 2 * std::clamp(x[i], -a, a) - x[i];
					break;
				case sphere:
				case inversion:
					{
						if (a <= 0 || (kind == sphere && b < a))
							return invalid;
						const T r = std::hypot(x[0], x[1], x[2]);
						if (kind == inversion && r == 0)
							return std::unexpected(NumericError::singular);
						if (kind == sphere && r >= b)
							return x;
						const auto ratio = kind == sphere ? b / std::max(r, a) : a / r;
						x = almond::math::scale(almond::math::scale(x, ratio), ratio);
						break;
					}
				case plane:
					{
						auto n = linalg::try_normalize(axis);
						if (!n)
							return std::unexpected(n.error());
						const T distance = linalg::dot(x, *n) - a;
						if (distance < 0)
							x = x - almond::math::scale(*n, 2 * distance);
						break;
					}
				case rotation:
					{
						auto rotation = linalg::Givens<VectorSpace<3>, T>::make(order[0], order[1], a);
						if (!rotation)
							return invalid;
						x = rotation->apply(x);
						break;
					}
				case permutation:
					if (!std::ranges::is_permutation(order, std::array{0u, 1u, 2u}))
						return invalid;
					x = linalg::make_vec(x[order[0]], x[order[1]], x[order[2]]);
					break;
				case radial:
				case angles:
					{
						if (kind == radial && a <= 0)
							return invalid;
						const T r = std::hypot(x[0], x[1], x[2]);
						if (!r)
							return V{};
						if (kind == radial)
							x = almond::math::scale(x / r, std::pow(r, a));
						else
						{
							const T theta = a * std::acos(std::clamp(x[2] / r, T{-1}, T{1}));
							const T phi = x[0] == 0 && x[1] == 0 ? T{} : b * std::atan2(x[1], x[0]);
							x = linalg::make_vec(r * std::sin(theta) * std::cos(phi),
							                     r * std::sin(theta) * std::sin(phi), r * std::cos(theta));
						}
						break;
					}
				case scale:
					x = almond::math::scale(x, a);
					break;
				case translation:
					x = x + axis;
					break;
				default:
					return invalid;
			}
			if (!detail::finite(x))
				return std::unexpected(NumericError::out_of_range);
			return x;
		}
	};
	template <class T>
	[[nodiscard]] auto transform_sequence(linalg::Vec3<T> x, std::span<const Fold<T>> ops)
		-> std::expected<linalg::Vec3<T>, NumericError>
	{
		for (auto& f : ops)
		{
			auto y = f(x);
			if (!y)
				return std::unexpected(y.error());
			x = *y;
		}
		return x;
	}
} // namespace almond::math::fractals
