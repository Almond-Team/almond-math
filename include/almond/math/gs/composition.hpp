#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <expected>
#include <optional>
#include <span>

#include "almond/math/core/numeric_error.hpp"

namespace almond::math::gs
{
	template <typename T>
	struct Composition
	{
		std::array<T, 3> color{};
		T transmittance{1};
		T accumulated_depth{};
		T accumulated_weight{};
		std::optional<T> median_depth;
		bool needs_median_replay{};
		[[nodiscard]] auto expected_depth() const -> std::optional<T>
		{
			if (accumulated_weight == 0)
				return {};
			return accumulated_depth / accumulated_weight;
		}
	};

	template <typename T>
	struct CompositionPolicy
	{
		T minimum_alpha{}, maximum_alpha{1}, stop_transmittance{};
	};

	/// Straight linear RGB in front-to-back order. A false result means no contribution.
	template <typename T>
	[[nodiscard]] auto accumulate(Composition<T>& state, std::type_identity_t<std::array<T, 3>> rgb, T alpha,
	                              T camera_z, CompositionPolicy<T> policy = {}) -> std::expected<bool, NumericError>
	{
		if (!(policy.minimum_alpha >= 0 && policy.minimum_alpha <= policy.maximum_alpha && policy.maximum_alpha <= 1 &&
		      policy.stop_transmittance >= 0 && policy.stop_transmittance <= 1))
			return std::unexpected(NumericError::invalid_argument);
		if (!std::isfinite(alpha))
			return std::unexpected(NumericError::non_finite);
		if (alpha < 0 || alpha > 1)
			return std::unexpected(NumericError::invalid_argument);
		alpha = std::min(alpha, policy.maximum_alpha);
		if (alpha == 0 || alpha < policy.minimum_alpha || state.transmittance <= policy.stop_transmittance)
			return false;
		if (!std::isfinite(camera_z) || !std::ranges::all_of(rgb,
		                                                     [](T v)
		                                                     {
																 return std::isfinite(v);
															 }))
			return std::unexpected(NumericError::non_finite);
		const T w = state.transmittance * alpha;
		auto next = state;
		for (std::size_t i = 0; i < 3; i++)
		{
			next.color[i] += w * rgb[i];
			if (!std::isfinite(next.color[i]))
				return std::unexpected(NumericError::out_of_range);
		}
		next.accumulated_weight += w;
		next.accumulated_depth += w * camera_z;
		if (!std::isfinite(next.accumulated_depth))
			return std::unexpected(NumericError::out_of_range);
		next.transmittance *= 1 - alpha;
		if (state.transmittance > T{.5} && next.transmittance <= T{.5})
			next.median_depth = camera_z;
		state = next;
		return true;
	}

	template <typename T>
	struct DepthLayer
	{
		T alpha, camera_z;
	};

	/// The second segment's own median need not cross the new threshold. Replay its accepted layers when needed.
	template <typename T>
	[[nodiscard]] auto combine_segments(const Composition<T>& front, const Composition<T>& back,
	                                    std::type_identity_t<std::span<const DepthLayer<T>>> accepted_back = {})
		-> Composition<T>
	{
		auto out = front;
		for (std::size_t i = 0; i < 3; ++i)
			out.color[i] += front.transmittance * back.color[i];
		out.transmittance *= back.transmittance;
		out.accumulated_depth += front.transmittance * back.accumulated_depth;
		out.accumulated_weight += front.transmittance * back.accumulated_weight;
		if (front.transmittance > T{.5} && out.transmittance <= T{.5})
		{
			if (front.transmittance == 1)
				out.median_depth = back.median_depth;
			if (!out.median_depth)
			{
				T t = front.transmittance;
				for (const auto& layer : accepted_back)
				{
					t *= 1 - layer.alpha;
					if (t <= T{.5})
					{
						out.median_depth = layer.camera_z;
						break;
					}
				}
			}
			out.needs_median_replay = !out.median_depth.has_value();
		}
		return out;
	}
} // namespace almond::math::gs
