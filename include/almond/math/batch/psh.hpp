#pragma once
#include "almond/math/batch/detail/channels.hpp"
#include "almond/math/spectral/psh/filter.hpp"
namespace almond::math::batch
{
	/// Columns are channels. Four output rows are I,Q,U,V in basis.frame().
	template <std::size_t L, class S>
	[[nodiscard]] auto evaluate_psh(const psh::Basis<L, S>& basis, MatrixView<const double> input,
	                                MatrixView<double> output) noexcept -> channel_detail::Result
	{
		using C = psh::Coefficients<L>;
		auto ok = channel_detail::validate(input, output, C::size, 4, double(C::size) * (double(L) + 1));
		if (!ok || !input.columns())
			return ok;
		auto add = [&](auto i, auto j, double k, bool first)
		{
			channel_detail::add(input, output, i, j, k, first);
		};
		for (std::size_t k = 0; k < C::scalar; k++)
		{
			auto y = basis.scalar_modes()[k];
			add(k, 0, y, k == 0);
			add(k + C::scalar, 3, y, k == 0);
		}
		if constexpr (L < 2)
			for (std::size_t c = 0; c < input.columns(); c++)
				output(1, c) = output(2, c) = 0;
		for (std::size_t k = 0; k < C::spin; k++)
		{
			auto y = basis.linear_modes()[k];
			auto i = k + 2 * C::scalar;
			add(i, 1, y.real, k == 0);
			add(i, 2, y.imaginary, k == 0);
			add(i + C::spin, 1, -y.imaginary, false);
			add(i + C::spin, 2, y.real, false);
		}
		return {};
	}
	template <std::size_t L>
	[[nodiscard]] auto rotate_psh(const sh::Rotation& plan, MatrixView<const double> input,
	                              MatrixView<double> output) noexcept -> channel_detail::Result
	{
		using C = psh::Coefficients<L>;
		if (plan.degree() != L || plan.blocks().empty())
			return std::unexpected(NumericError::invalid_argument);
		auto ok = channel_detail::validate(input, output, C::size, C::size, 4. * double(L) + 2);
		if (!ok || !input.columns())
			return ok;
		std::size_t start = 0;
		for (std::size_t l = 0; l <= L; l++)
		{
			auto n = 2 * l + 1;
			for (std::size_t c = 0; c < (l < 2 ? 2u : 4u); c++)
			{
				const auto offset = l * l + (c < 2 ? c * C::scalar : 2 * C::scalar + (c - 2) * C::spin - 4);
				for (std::size_t i = 0; i < n; i++)
					for (std::size_t j = 0; j < n; j++)
						channel_detail::add(input, output, offset + j, offset + i, plan.blocks()[start + i * n + j],
						                    j == 0);
			}
			start += n * n;
		}
		return {};
	}
	template <std::size_t L>
	[[nodiscard]] auto filter_psh(const psh::Zonal<L>& kernel, MatrixView<const double> input,
	                              MatrixView<double> output) noexcept -> channel_detail::Result
	{
		using C = psh::Coefficients<L>;
		double bound = 1;
		for (auto b : kernel.bands())
			bound = std::max({bound, std::abs(b.intensity), std::abs(b.circular), std::abs(b.linear.real),
			                  std::abs(b.linear.imaginary)});
		auto ok = channel_detail::validate(input, output, C::size, C::size, 4 * bound);
		if (!ok || !input.columns())
			return ok;
		for (std::size_t l = 0; l <= L; l++)
		{
			const auto b = kernel.bands()[l];
			for (std::size_t i = l * l; i < (l + 1) * (l + 1); i++)
			{
				channel_detail::add(input, output, i, i, b.intensity, true);
				channel_detail::add(input, output, i + C::scalar, i + C::scalar, b.circular, true);
				if (l >= 2)
				{
					auto k = i + 2 * C::scalar - 4, j = k + C::spin;
					channel_detail::add(input, output, k, k, b.linear.real, true);
					channel_detail::add(input, output, j, k, -b.linear.imaginary, false);
					channel_detail::add(input, output, k, j, b.linear.imaginary, true);
					channel_detail::add(input, output, j, j, b.linear.real, false);
				}
			}
		}
		return {};
	}
} // namespace almond::math::batch
