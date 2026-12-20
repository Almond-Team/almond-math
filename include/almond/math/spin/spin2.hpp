#pragma once
#include "almond/math/ga/sparse.hpp"
#include "almond/math/spin/module.hpp"
namespace almond::math::spin
{
	template <typename T = float, typename From = void, typename To = From>
	class Spin2
	{
	public:
		using Complex = numbers::Complex<T>;
		[[nodiscard]] static auto make(Complex phase) noexcept -> std::expected<Spin2, NumericError>
		{
			const auto norm = std::hypot(phase.real, phase.imaginary);
			if (!std::isfinite(norm))
				return std::unexpected(NumericError::non_finite);
			if (std::abs(norm - 1) > 64 * std::numeric_limits<T>::epsilon())
				return std::unexpected(NumericError::invalid_argument);
			return Spin2{{phase.real / norm, phase.imaginary / norm}};
		}
		[[nodiscard]] static auto rotation(T angle) noexcept -> std::expected<Spin2, NumericError>
		{
			return make({std::cos(angle / 2), std::sin(angle / 2)});
		}
		[[nodiscard]] static constexpr auto identity() noexcept -> Spin2
		requires std::same_as<From, To>
		{
			return Spin2{{1, 0}};
		}
		[[nodiscard]] constexpr auto raw() const noexcept
		{
			return z_;
		}
		[[nodiscard]] constexpr auto opposite() const noexcept
		{
			return Spin2{-z_};
		}
		[[nodiscard]] constexpr auto apply(const Spinor<Module::phase, T, From>& x) const noexcept
			-> Spinor<Module::phase, T, To>
		{
			Spinor<Module::phase, T, To> y;
			y[0] = z_ * x[0];
			return y;
		}
		[[nodiscard]] constexpr auto apply(const linalg::Vec2<T, From>& x) const noexcept
		{
			const auto y = z_ * z_ * Complex{x[0], x[1]};
			return linalg::make_vec<T, To>(y.real, y.imaginary);
		}
		[[nodiscard]] constexpr auto matrix() const noexcept
		{
			const auto z = z_ * z_;
			linalg::LinearMap<VectorSpace<2, From>, VectorSpace<2, To>, T> m;
			m(0, 0) = m(1, 1) = z.real;
			m(1, 0) = z.imaginary;
			m(0, 1) = -z.imaginary;
			return m;
		}
		[[nodiscard]] constexpr auto rotor() const noexcept
		{
			return ga::SparseMV<ga::Ega2<From>, T, 0, 3>{{z_.real, -z_.imaginary}};
		}

	private:
		explicit constexpr Spin2(Complex z) noexcept : z_(z) {}
		Complex z_;
	};
	template <typename T, typename A, typename B, typename C>
	[[nodiscard]] auto compose(const Spin2<T, B, C>& g, const Spin2<T, A, B>& h) noexcept
	{
		return *Spin2<T, A, C>::make(g.raw() * h.raw());
	}
	template <typename T, typename A, typename B>
	[[nodiscard]] auto inverse(const Spin2<T, A, B>& g) noexcept
	{
		return *Spin2<T, B, A>::make(numbers::conjugate(g.raw()));
	}
} // namespace almond::math::spin
