#pragma once

#include <bit>
#include <concepts>
#include <cstdint>
#include <expected>

#include "almond/math/core/conversion.hpp"
#include "almond/math/numbers/detail/compact_codec.hpp"

namespace almond::math
{
	namespace numbers
	{
		namespace compact_detail
		{
			enum class Format
			{
				binary16,
				bfloat16
			};
			template <Format F>
			class CompactFloat
			{
			public:
				constexpr CompactFloat() noexcept = default;
				[[nodiscard]] static constexpr auto from_bits(std::uint16_t bits) noexcept -> CompactFloat
				{
					CompactFloat value;
					value.bits_ = bits;
					return value;
				}
				[[nodiscard]] constexpr auto bits() const noexcept -> std::uint16_t
				{
					return bits_;
				}
				[[nodiscard]] explicit constexpr operator float() const noexcept
				{
					if constexpr (F == Format::binary16)
						return codec::decode_half(bits_);
					else
						return codec::decode_bfloat(bits_);
				}

			private:
				std::uint16_t bits_{};
			};
		} // namespace compact_detail
		using F16 = compact_detail::CompactFloat<compact_detail::Format::binary16>;
		using BF16 = compact_detail::CompactFloat<compact_detail::Format::bfloat16>;
		template <class T>
		concept CompactCoefficient = std::same_as<T, F16> || std::same_as<T, BF16>;

		template <class X>
		requires CompactCoefficient<detail::coefficient_type_t<X>>
		[[nodiscard]] constexpr auto widen(const X& value)
		{
			return numeric::map_coefficients(value,
			                                 [](auto v, std::size_t)
			                                 {
												 return static_cast<float>(v);
											 });
		}

		template <CompactCoefficient T, class X>
		requires std::same_as<detail::coefficient_type_t<X>, float>
		[[nodiscard]] constexpr auto narrow(const X& value)
		{
			return numeric::map_coefficients(value,
			                                 [](float x, std::size_t)
			                                 {
												 const auto code = std::same_as<T, F16> ? codec::encode_half(x) :
												                                          codec::encode_bfloat(x);
												 return T::from_bits(static_cast<std::uint16_t>(code));
											 });
		}

		/// Round to nearest, ties to even. Reject non-finite inputs and finite overflow.
		template <CompactCoefficient T, class X>
		requires std::same_as<detail::coefficient_type_t<X>, float>
		[[nodiscard]] constexpr auto try_narrow(const X& value)
		{
			return numeric::try_map_coefficients(value,
			                                     [](float x, std::size_t) -> std::expected<T, NumericError>
			                                     {
													 if ((std::bit_cast<std::uint32_t>(x) & 0x7fffffffu) >= 0x7f800000u)
														 return std::unexpected(NumericError::non_finite);
													 const T result = narrow<T>(x);
													 if ((result.bits() & 0x7fffu) ==
													     (std::same_as<T, F16> ? 0x7c00u : 0x7f80u))
														 return std::unexpected(NumericError::out_of_range);
													 return result;
												 });
		}
	} // namespace numbers

	template <numbers::CompactCoefficient T>
	struct coefficient_traits<T>
	{
		using storage_type = T;
		using compute_type = float;
		using accumulator_type = float;
	};
} // namespace almond::math
