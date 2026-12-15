#pragma once

#include <concepts>
#include <cstdint>

namespace almond::math
{
	namespace detail
	{
		template <typename T>
		concept SupportedCoefficient = std::same_as<T, float> || std::same_as<T, double>;

		template <typename T>
		concept IntegralCoefficient = std::same_as<T, std::int32_t> || std::same_as<T, std::uint32_t>;

		template <typename T>
		concept StorageCoefficient = SupportedCoefficient<T> || IntegralCoefficient<T>;
	} // namespace detail

	template <detail::SupportedCoefficient T>
	struct coefficient_traits
	{
		[[nodiscard]] static constexpr auto zero() noexcept -> T
		{
			return T{0};
		}

		[[nodiscard]] static constexpr auto one() noexcept -> T
		{
			return T{1};
		}
	};
} // namespace almond::math
