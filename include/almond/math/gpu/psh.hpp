#pragma once
#include <bit>
#include <cstdint>

#include "almond/math/spectral/psh/basis.hpp"
namespace almond::math::gpu
{
	using WaveWords = std::array<std::uint32_t, 9>;
	using StokesWords = std::array<std::uint32_t, 13>;
	using PSHWords = std::array<std::uint32_t, 56>;
	template <class S>
	[[nodiscard]] auto wave_words(const polarization::Frame<S>& f) noexcept -> WaveWords
	{
		WaveWords words{};
		std::size_t k = 0;
		for (auto axis : {f.a(), f.b(), f.d()})
			for (std::size_t i = 0; i < 3; i++)
				words[k++] = std::bit_cast<std::uint32_t>(static_cast<float>(axis[i]));
		return words;
	}
	template <class S>
	[[nodiscard]] auto stokes_words(const polarization::Stokes<S>& sample) noexcept
		-> std::expected<StokesWords, NumericError>
	{
		StokesWords words{};
		const auto frame = wave_words(sample.frame);
		std::copy(frame.begin(), frame.end(), words.begin());
		std::size_t k = frame.size();
		for (double x : {sample.i, sample.q, sample.u, sample.v})
		{
			if (!(std::abs(x) <= std::numeric_limits<float>::max()))
				return std::unexpected(NumericError::out_of_range);
			words[k++] = std::bit_cast<std::uint32_t>(static_cast<float>(x));
		}
		return words;
	}
	template <std::size_t L>
	requires(L <= 3)
	[[nodiscard]] auto psh_words(const psh::Coefficients<L>& c) noexcept -> std::expected<PSHWords, NumericError>
	{
		PSHWords words{};
		using C = psh::Coefficients<L>;
		for (std::size_t i = 0; i < C::size; i++)
		{
			if (!(std::abs(c.data[i]) <= std::numeric_limits<float>::max()))
				return std::unexpected(NumericError::out_of_range);
			const auto k = i < C::scalar               ? i :
			               i < 2 * C::scalar           ? 16 + i - C::scalar :
			               i < 2 * C::scalar + C::spin ? 32 + i - 2 * C::scalar :
			                                             44 + i - 2 * C::scalar - C::spin;
			words[k] = std::bit_cast<std::uint32_t>(static_cast<float>(c.data[i]));
		}
		return words;
	}
} // namespace almond::math::gpu
