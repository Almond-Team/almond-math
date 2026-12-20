#pragma once

#include <algorithm>
#include <array>

#include "almond/math/geometry/trs.hpp"
#include "almond/math/linalg/rotation.hpp"

namespace almond::math::geometry
{
	enum class RotationBlend
	{
		spherical,
		normalized
	};

	template <detail::SupportedCoefficient T, typename From, typename To>
	[[nodiscard]] auto interpolate(const TRS<T, From, To>& a, const TRS<T, From, To>& b,
	                               std::type_identity_t<T> parameter, RotationBlend method) noexcept
		-> std::expected<TRS<T, From, To>, NumericError>
	{
		if (!detail::finite(a.rigid.translation.coordinates()) || !detail::finite(b.rigid.translation.coordinates()) ||
		    !detail::finite(a.factors) || !detail::finite(b.factors))
			return std::unexpected(NumericError::non_finite);
		auto rotation = method == RotationBlend::spherical ?
		                    linalg::slerp(a.rigid.rotation, b.rigid.rotation, parameter) :
		                    linalg::nlerp(a.rigid.rotation, b.rigid.rotation, parameter);
		if (!rotation)
			return std::unexpected(rotation.error());
		if (parameter == T{})
			return a;
		if (parameter == T{1})
			return b;
		auto offset = linalg::mix(a.rigid.translation.coordinates(), b.rigid.translation.coordinates(), parameter);
		auto scale = linalg::mix(a.factors, b.factors, parameter);
		if (!detail::finite(offset) || !detail::finite(scale))
			return std::unexpected(NumericError::out_of_range);
		return TRS<T, From, To>{{*rotation, Displacement<T, To>{offset}}, scale};
	}

	namespace blending
	{
		template <typename T>
		[[nodiscard]] auto normalize_weights(std::array<T, 4>& weights) noexcept
			-> std::expected<std::size_t, NumericError>
		{
			for (auto w : weights)
				if (!std::isfinite(w))
					return std::unexpected(NumericError::non_finite);
			if (std::ranges::min(weights) < T{})
				return std::unexpected(NumericError::invalid_argument);
			const auto it = std::ranges::max_element(weights);
			const auto largest = *it;
			if (largest == T{})
				return std::unexpected(NumericError::zero_weight);
			T total{};
			for (auto& w : weights)
			{
				w /= largest;
				total += w;
			}

			for (auto& w : weights)
				w /= total;
			return static_cast<std::size_t>(it - weights.begin());
		}
	} // namespace blending
	template <detail::SupportedCoefficient T, typename From, typename To>
	[[nodiscard]] auto lbs4(const std::array<Affine<T, From, To>, 4>& maps,
	                        std::array<std::type_identity_t<T>, 4> weights) noexcept
		-> std::expected<Affine<T, From, To>, NumericError>
	{
		auto pivot = blending::normalize_weights(weights);
		if (!pivot)
			return std::unexpected(pivot.error());
		Affine<T, From, To> result{};
		linalg::Vec3<T, To> offset{};
		for (std::size_t i = 0; i < 4; ++i)
		{
			const auto& map = maps.at(i);
			if (!detail::finite(map.linear) || !detail::finite(map.translation.coordinates()))
				return std::unexpected(NumericError::non_finite);
			const auto factor = weights.at(i);
			result.linear = result.linear + scale(map.linear, factor);
			offset = offset + scale(map.translation.coordinates(), factor);
		}
		if (!detail::finite(offset) || !detail::finite(result.linear))
			return std::unexpected(NumericError::out_of_range);
		result.translation = Displacement<T, To>{offset};
		return result;
	}
} // namespace almond::math::geometry
