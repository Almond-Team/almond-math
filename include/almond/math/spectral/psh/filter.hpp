#pragma once
#include "almond/math/spectral/psh/basis.hpp"
#include "almond/math/spectral/sh/rotation.hpp"
namespace almond::math::psh
{
	/// Both quadratures use the same real rotation blocks as I and V.
	template <std::size_t L>
	[[nodiscard]] auto rotate(const sh::Rotation& plan, const Coefficients<L>& x) noexcept
		-> std::expected<Coefficients<L>, NumericError>
	{
		using C = Coefficients<L>;
		if (plan.degree() != L || plan.blocks().empty())
			return std::unexpected(NumericError::invalid_argument);
		C y{};
		std::size_t start = 0;
		for (std::size_t l = 0; l <= L; l++)
		{
			const auto n = 2 * l + 1;
			for (std::size_t c = 0; c < (l < 2 ? 2u : 4u); c++)
			{
				const auto offset = l * l + (c < 2 ? c * C::scalar : 2 * C::scalar + (c - 2) * C::spin - 4);
				for (std::size_t i = 0; i < n; i++)
				{
					double v = 0;
					for (std::size_t j = 0; j < n; j++)
						v += plan.blocks()[start + i * n + j] * x.data[offset + j];
					if (!std::isfinite(v))
						return std::unexpected(NumericError::out_of_range);
					y.data[offset + i] = v;
				}
			}
			start += n * n;
		}
		return y;
	}
	/// Axisymmetric kernel after shortest-arc transport. Complex gain mixes linear quadratures.
	struct Response
	{
		double intensity{}, circular{};
		Complex linear{};
	};
	template <std::size_t L>
	class Zonal
	{
	public:
		/// A quadrature node in cos(theta). Weight excludes azimuth.
		[[nodiscard]] auto add(double z, double weight, Response kernel) noexcept -> std::expected<void, NumericError>
		{
			if (!(std::abs(z) <= 1) || !std::isfinite(weight) || weight < 0)
				return std::unexpected(NumericError::invalid_argument);
			auto updated = bands_;
			const double w = weight * 2 * std::numbers::pi;
			double prev = 0, p = 1, spin_prev = 0, spin = 0;
			for (std::size_t l = 0; l <= L; l++)
			{
				const double j = double(l);
				if (l)
				{
					const double next = ((2 * j - 1) * z * p - (j - 1) * prev) / j;
					prev = p;
					p = next;
				}
				// Wigner small-d(l,2,2), seeded by cos(theta/2)^4.
				if (l == 2)
					spin = .25 * (1 + z) * (1 + z);
				if (l > 2)
				{
					const auto next =
						((2 * j - 1) * (j * (j - 1) * z - 4) * spin - j * ((j - 1) * (j - 1) - 4) * spin_prev) /
						((j - 1) * (j * j - 4));
					spin_prev = spin;
					spin = next;
				}
				auto& r = updated[l];
				r.intensity += w * p * kernel.intensity;
				r.circular += w * p * kernel.circular;
				r.linear = r.linear + kernel.linear * (w * spin);
				if (!std::isfinite(r.intensity) || !std::isfinite(r.circular) || !std::isfinite(r.linear.real) ||
				    !std::isfinite(r.linear.imaginary))
					return std::unexpected(NumericError::non_finite);
			}
			bands_ = updated;
			return {};
		}
		[[nodiscard]] auto apply(Coefficients<L> x) const noexcept -> std::expected<Coefficients<L>, NumericError>
		{
			using C = Coefficients<L>;
			for (std::size_t l = 0; l <= L; l++)
			{
				const auto& r = bands_[l];
				for (std::size_t i = l * l; i < (l + 1) * (l + 1); i++)
				{
					x.data[i] *= r.intensity;
					x.data[i + C::scalar] *= r.circular;
					if (l >= 2)
					{
						auto k = i + 2 * C::scalar - 4;
						const auto p = Complex{x.data[k], x.data[k + C::spin]} * r.linear;
						x.data[k] = p.real;
						x.data[k + C::spin] = p.imaginary;
					}
				}
			}
			for (double v : x.data)
				if (!std::isfinite(v))
					return std::unexpected(NumericError::out_of_range);
			return x;
		}
		[[nodiscard]] auto bands() const& noexcept -> std::span<const Response>
		{
			return bands_;
		}
		auto bands() const&& = delete;

	private:
		std::array<Response, L + 1> bands_{};
	};
} // namespace almond::math::psh
