#pragma once
#include "almond/math/numbers/extension.hpp"
#include "almond/math/polarization/stokes.hpp"
#include "almond/math/spectral/sh/basis.hpp"
namespace almond::math::psh
{
	using Complex = numbers::Complex<double>;
	enum class Channel
	{
		intensity,
		circular,
		linear_real,
		linear_imaginary
	};
	/// Scalar bands in real SH order, then the two quadratures of the spin basis, starting at l=2.
	template <std::size_t L>
	struct Coefficients
	{
		static_assert(sh::size(L) && *sh::size(L) <= std::numeric_limits<std::size_t>::max() / (4 * sizeof(double)));
		static constexpr auto scalar = *sh::size(L);
		static constexpr auto spin = scalar > 4 ? scalar - 4 : 0;
		static constexpr auto size = 2 * (scalar + spin);
		std::array<double, size> data{};
		[[nodiscard]] static constexpr auto index(Channel channel, std::size_t l, std::ptrdiff_t m) noexcept
			-> std::expected<std::size_t, NumericError>
		{
			auto offset = sh::index(l, m);
			if (l > L || !offset)
				return std::unexpected(NumericError::out_of_range);
			switch (channel)
			{
				case Channel::intensity:
					return *offset;
				case Channel::circular:
					return scalar + *offset;
				case Channel::linear_real:
				case Channel::linear_imaginary:
					if (l >= 2)
						return 2 * scalar + (*offset - 4) + (channel == Channel::linear_real ? 0 : spin);
			}
			return std::unexpected(NumericError::out_of_range);
		}
	};
	namespace spin_detail
	{
		/// Conjugated Wigner column -2, multiplied by sqrt((2l+1)/(4 pi)), PolarSH Eq. 106.
		template <std::size_t L, class Space>
		auto modes(const polarization::Frame<Space>& f) noexcept -> std::array<Complex, Coefficients<L>::spin>
		{
			std::array<Complex, Coefficients<L>::spin> y{};
			if constexpr (L >= 2)
			{
				constexpr double h = std::numbers::sqrt2 / 2;
				const auto a = f.a(), b = f.b(), d = f.d();
				const Complex x{a[0], b[0]}, t{a[1], b[1]}, z{a[2], b[2]};
				const auto low = (x - t * Complex{0, 1}) * .5, mid = z * h, high = -(x + t * Complex{0, 1}) * .5;
				const auto c = std::sqrt(5 / (4 * std::numbers::pi));
				y[0] = low * low * c;
				y[1] = low * mid * (std::numbers::sqrt2 * c);
				y[2] = (low * high + mid * mid) * (std::sqrt(2. / 3) * c);
				y[3] = mid * high * (std::numbers::sqrt2 * c);
				y[4] = high * high * c;
				// Project the product of spin -2 and column zero onto maximal angular momentum.
				const Complex minus = Complex{d[0], -d[1]} * h, plus = -numbers::conjugate(minus);
				for (std::size_t l = 3; l <= L; l++)
				{
					const double k = double(l);
					const auto factor = std::sqrt((2 * k + 1) / ((2 * k - 1) * 2 * (k - 2) * (k + 2)));
					const auto prev = (l - 1) * (l - 1) - 4;
					for (std::size_t i = 0; i <= 2 * l; i++)
					{
						const double p = double(i), q = double(2 * l - i);
						Complex v{};
						if (i + 2 <= 2 * l)
							v = v + y[prev + i] * minus * std::sqrt(q * (q - 1));
						if (i > 0 && i < 2 * l)
							v = v + y[prev + i - 1] * (d[2] * std::sqrt(2 * p * q));
						if (i >= 2)
							v = v + y[prev + i - 2] * plus * std::sqrt(p * (p - 1));
						y[l * l - 4 + i] = v * factor;
					}
				}
			}
			return y;
		}
	} // namespace spin_detail
	template <std::size_t L, class Space = void>
	class Basis
	{
		using C = Coefficients<L>;

	public:
		using Frame = polarization::Frame<Space>;
		using Light = polarization::Stokes<Space>;
		[[nodiscard]] static auto make(const Frame& f) noexcept -> std::expected<Basis, NumericError>
		{
			Basis b{f};
			if constexpr (L <= 3)
			{
				const auto d = f.d();
				auto y = sh::basis_detail::polynomial(d[0], d[1], d[2]);
				std::copy_n(y.begin(), C::scalar, b.scalar_.begin());
			}
			else if (auto ok = sh::basis(L, f.direction(), b.scalar_); !ok)
				return std::unexpected(ok.error());
			b.spin_ = spin_detail::modes<L>(f);
			// Same unitary change of order as for scalar SH. Both quadratures now rotate with real SH blocks.
			for (std::size_t l = 2; l <= L; l++)
				for (std::size_t m = 1; m <= l; m++)
				{
					auto center = l * (l + 1) - 4;
					const auto a = b.spin_[center + m], z = b.spin_[center - m] * (m % 2 ? -1. : 1.);
					b.spin_[center + m] = (a + z) * (std::numbers::sqrt2 / 2);
					b.spin_[center - m] = (a - z) * Complex{0, -std::numbers::sqrt2 / 2};
				}
			return b;
		}
		[[nodiscard]] auto evaluate(const C& coefficients) const noexcept -> std::expected<Light, NumericError>
		{
			const auto& a = coefficients.data;
			Light result{frame_};
			for (std::size_t i = 0; i < C::scalar; i++)
			{
				result.i += a[i] * scalar_[i];
				result.v += a[C::scalar + i] * scalar_[i];
			}
			Complex p{};
			for (std::size_t i = 0; i < C::spin; i++)
			{
				auto k = 2 * C::scalar + i;
				p = p + spin_[i] * Complex{a[k], a[k + C::spin]};
			}
			result.q = p.real;
			result.u = p.imaginary;
			if (!result.finite())
				return std::unexpected(NumericError::out_of_range);
			return result;
		}
		[[nodiscard]] auto accumulate(C& coefficients, const Light& x, double solid_angle) const noexcept
			-> std::expected<void, NumericError>
		{
			if (!x.frame.matches(frame_) || solid_angle < 0)
				return std::unexpected(NumericError::invalid_argument);
			if (!x.finite() || !std::isfinite(solid_angle))
				return std::unexpected(NumericError::non_finite);
			C next = coefficients;
			auto& a = next.data;
			for (std::size_t i = 0; i < C::scalar; i++)
			{
				const auto w = scalar_[i] * solid_angle;
				a[i] += x.i * w;
				a[i + C::scalar] += x.v * w;
			}
			for (std::size_t i = 0; i < C::spin; i++)
			{
				const auto p = Complex{x.q, x.u} * numbers::conjugate(spin_[i]) * solid_angle;
				const auto k = 2 * C::scalar + i;
				a[k] += p.real;
				a[k + C::spin] += p.imaginary;
			}
			for (double v : a)
				if (!std::isfinite(v))
					return std::unexpected(NumericError::out_of_range);
			coefficients = next;
			return {};
		}
		[[nodiscard]] auto frame() const noexcept
		{
			return frame_;
		}
		[[nodiscard]] auto scalar_modes() const& noexcept -> std::span<const double>
		{
			return scalar_;
		}
		[[nodiscard]] auto linear_modes() const& noexcept -> std::span<const Complex>
		{
			return spin_;
		}
		auto scalar_modes() const&& = delete;
		auto linear_modes() const&& = delete;

	private:
		explicit Basis(Frame f) : frame_(f) {}
		Frame frame_;
		std::array<double, C::scalar> scalar_{};
		std::array<Complex, C::spin> spin_{};
	};
} // namespace almond::math::psh
