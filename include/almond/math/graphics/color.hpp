#pragma once

#include <algorithm>
#include <cmath>
#include <expected>
#include <span>
#include <type_traits>

#include "almond/math/linalg/vector_ops.hpp"

namespace almond::math::graphics
{
	enum class ColorEncoding
	{
		linear_rgb,
		srgb
	};

	/// Normalized RGB channels in [0, 1].
	template <detail::SupportedCoefficient T, ColorEncoding Encoding>
	class Color
	{
	public:
		[[nodiscard]] static auto make(linalg::Vec3<T> channels) noexcept -> std::expected<Color, NumericError>
		{
			if (!detail::finite(channels))
			{
				return std::unexpected(NumericError::non_finite);
			}
			constexpr auto dimension = linalg::Vec3<T>::shape_type::size;
			if (!std::ranges::all_of(std::span{channels.coefficients().data(), dimension},
			                         [](T channel)
			                         {
										 return channel >= T{} && channel <= T{1};
									 }))
			{
				return std::unexpected(NumericError::invalid_argument);
			}
			return Color{channels};
		}

		[[nodiscard]] constexpr auto channels() const& noexcept -> const linalg::Vec3<T>&
		{
			return channels_;
		}
		[[nodiscard]] constexpr auto channels() const&& noexcept -> linalg::Vec3<T>
		{
			return channels_;
		}

	private:
		explicit constexpr Color(linalg::Vec3<T> channels) noexcept : channels_{channels} {}
		linalg::Vec3<T> channels_;
	};

	template <detail::SupportedCoefficient T = float>
	using LinearRgb = Color<T, ColorEncoding::linear_rgb>;

	template <detail::SupportedCoefficient T = float>
	using Srgb = Color<T, ColorEncoding::srgb>;

	namespace color_detail
	{
		template <detail::SupportedCoefficient T>
		[[nodiscard]] auto encode(T linear) noexcept -> T
		{
			constexpr auto threshold = static_cast<T>(0.0031308);
			constexpr auto slope = static_cast<T>(12.92);
			constexpr auto amplitude = static_cast<T>(1.055);
			constexpr auto offset = static_cast<T>(0.055);
			constexpr auto gamma = static_cast<T>(2.4);
			return linear <= threshold ? slope * linear :
			                             std::min(T{1}, (amplitude * std::pow(linear, T{1} / gamma)) - offset);
		}

		template <detail::SupportedCoefficient T>
		[[nodiscard]] auto decode(T encoded) noexcept -> T
		{
			constexpr auto threshold = static_cast<T>(0.04045);
			constexpr auto slope = static_cast<T>(12.92);
			constexpr auto amplitude = static_cast<T>(1.055);
			constexpr auto offset = static_cast<T>(0.055);
			constexpr auto gamma = static_cast<T>(2.4);
			return encoded <= threshold ? encoded / slope :
			                              std::min(T{1}, std::pow((encoded + offset) / amplitude, gamma));
		}
	} // namespace color_detail

	template <detail::SupportedCoefficient T>
	[[nodiscard]] auto to_linear(const Srgb<T>& value) noexcept -> LinearRgb<T>
	{
		const auto& channels = value.channels();
		// Transfer functions preserve the admitted domain.
		// NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)
		return *LinearRgb<T>::make(linalg::make_vec(
			color_detail::decode(channels[0]), color_detail::decode(channels[1]), color_detail::decode(channels[2])));
	}

	template <detail::SupportedCoefficient T>
	[[nodiscard]] auto to_srgb(const LinearRgb<T>& value) noexcept -> Srgb<T>
	{
		const auto& channels = value.channels();
		// NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)
		return *Srgb<T>::make(linalg::make_vec(color_detail::encode(channels[0]), color_detail::encode(channels[1]),
		                                       color_detail::encode(channels[2])));
	}

	/// Interpolates light in linear RGB. weight must be in [0, 1].
	template <detail::SupportedCoefficient T>
	[[nodiscard]] auto mix(const LinearRgb<T>& first, const LinearRgb<T>& second,
	                       std::type_identity_t<T> weight) noexcept -> std::expected<LinearRgb<T>, NumericError>
	{
		if (!std::isfinite(weight))
		{
			return std::unexpected(NumericError::non_finite);
		}
		if (weight < T{} || weight > T{1})
		{
			return std::unexpected(NumericError::invalid_argument);
		}
		return LinearRgb<T>::make(linalg::mix(first.channels(), second.channels(), weight));
	}
} // namespace almond::math::graphics
