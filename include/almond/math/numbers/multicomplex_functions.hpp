#pragma once
#include <array>
#include <numbers>
#include <utility>

#include "almond/math/numbers/functions.hpp"
#include "almond/math/numbers/multicomplex.hpp"

namespace almond::math::numbers
{
	namespace mc
	{
		enum class Domain
		{
			analytic,
			boundary_value
		};
		template <Value Z>
		struct Branches
		{
			// Bit k-2 of the index selects i_k = -i_1. Odd sheets negate a square root.
			std::array<int, count<Z> / 2> sheets{};
			Domain domain{Domain::analytic};
		};

		namespace spectral
		{
			template <bool Root, Value Z>
			auto branch(const Z& z, const Branches<Z>& branches) -> std::expected<Z, NumericError>
			{
				if (!is_finite(z))
					return std::unexpected(NumericError::non_finite);
				using T = scalar_t<Z>;
				using C = Complex<T>;
				return apply(z, Z{},
				             [&](C c, C, std::size_t index) -> std::expected<C, NumericError>
				             {
								 if (!Root && c == C{})
									 return std::unexpected(NumericError::zero_divisor);
								 if (branches.domain == Domain::analytic && c.imaginary == 0 && c.real <= 0)
									 return std::unexpected(NumericError::branch_cut);
								 const auto sheet = branches.sheets[index];
								 if constexpr (Root)
								 {
									 const auto r = numbers::try_sqrt(c);
									 if (!r)
										 return r;
									 return sheet % 2 == 0 ? *r : -*r;
								 }
								 else
								 {
									 auto r = numbers::try_log(c);
									 if (!r)
										 return r;
									 r->imaginary += T(2) * std::numbers::pi_v<T> * static_cast<T>(sheet);
									 return checked_result(*r);
								 }
							 });
			}
		} // namespace spectral

		template <Value Z>
		[[nodiscard]] auto try_log(const Z& z, const Branches<Z>& branches)
		{
			return spectral::branch<false>(z, branches);
		}
		template <Value Z>
		[[nodiscard]] auto try_sqrt(const Z& z, const Branches<Z>& branches)
		{
			return spectral::branch<true>(z, branches);
		}
		namespace analytic
		{
			template <Value Z>
			auto sin_cos(const Z& z) -> std::pair<Z, Z>
			{
				if constexpr (traits<Z>::order == 1)
				{
					const std::complex<scalar_t<Z>> c{z.real, z.imaginary};
					const auto s = std::sin(c), r = std::cos(c);
					return {{s.real(), s.imag()}, {r.real(), r.imag()}};
				}
				else
				{
					constexpr auto unit = basis<1, typename Z::base_type>();
					const auto [s, c] = sin_cos(z.real);
					const auto [sh, ch] = sin_cos(unit * z.imaginary);
					// sinh(b) = -i_1 sin(i_1 b); no differences of nearby exponentials.
					const auto b = -unit * sh;
					return {{s * ch, c * b}, {c * ch, -s * b}};
				}
			}
		} // namespace analytic
	} // namespace mc

	template <mc::Value B>
	[[nodiscard]] auto try_exp(const Extension<B, -1>& z) noexcept -> std::expected<Extension<B, -1>, NumericError>
	{
		if (!is_finite(z))
			return std::unexpected(NumericError::non_finite);
		const auto r = try_exp(z.real);
		if (!r)
			return std::unexpected(r.error());
		const auto [s, c] = mc::analytic::sin_cos(z.imaginary);
		return checked_result(Extension<B, -1>{*r * c, *r * s});
	}
	template <mc::Value B>
	[[nodiscard]] auto try_sin(const Extension<B, -1>& z) noexcept -> std::expected<Extension<B, -1>, NumericError>
	{
		if (!is_finite(z))
			return std::unexpected(NumericError::non_finite);
		return checked_result(mc::analytic::sin_cos(z).first);
	}
	template <mc::Value B>
	[[nodiscard]] auto try_cos(const Extension<B, -1>& z) noexcept -> std::expected<Extension<B, -1>, NumericError>
	{
		if (!is_finite(z))
			return std::unexpected(NumericError::non_finite);
		return checked_result(mc::analytic::sin_cos(z).second);
	}
} // namespace almond::math::numbers
