#pragma once
#include <memory_resource>
#include <vector>

#include "almond/math/numbers/extension.hpp"
#include "almond/math/spectral/sh/basis.hpp"

namespace almond::math::sh
{
	template <class Frame = void>
	class Differential
	{
		using Vector = linalg::Vec3<double, Frame>;
		using C = numbers::Complex<double>;

	public:
		/// Differentiate evaluation at normalize(direction). No angle coordinates or pole branch.
		[[nodiscard]] static auto make(std::size_t degree, geometry::Direction<double, Frame> direction,
		                               std::span<const double> coefficients,
		                               std::pmr::memory_resource& memory = *std::pmr::get_default_resource())
			-> std::expected<Differential, NumericError>
		{
			if (sh::size(degree) != coefficients.size())
				return std::unexpected(NumericError::invalid_argument);
			Differential result{coefficients.size(), memory};
			auto& d = direction.coordinates();
			const double length = std::hypot(d[0], d[1], d[2]);
			if (!std::isfinite(length))
				return std::unexpected(NumericError::non_finite);
			if (length == 0)
				return std::unexpected(NumericError::zero_length);
			auto y = result.values();
			if (auto ok = basis(degree, direction, y); !ok)
				return std::unexpected(ok.error());
			Vector angular{};
			for (std::size_t i = 0; i < y.size(); ++i)
				result.value_ += coefficients[i] * y[i];
			if (!std::isfinite(result.value_))
				return std::unexpected(NumericError::non_finite);
			constexpr double inv = std::numbers::sqrt2 / 2;
			for (std::size_t l = 1; l <= degree; ++l)
			{
				const auto center = l * (l + 1);
				const auto mode = [&](std::size_t m) -> C
				{
					return m ? C{y[center + m] * inv, y[center - m] * inv} : C{y[center]};
				};
				// Infinitesimal rotation about each Cartesian axis via the two adjacent orders.
				for (std::size_t m = 0; m <= l; ++m)
				{
					const double h = double(l), k = double(m);
					const C plus = m == l ? C{} : mode(m + 1) * std::sqrt((h - k) * (h + k + 1));
					const C minus = m == 0 ? -numbers::conjugate(plus) : mode(m - 1) * std::sqrt((h + k) * (h - k + 1));
					const C dx = (plus + minus) * C{0, .5}, dy = (plus - minus) * .5, dz = mode(m) * C{0, k};
					const double a = coefficients[center + m] * (m ? std::numbers::sqrt2 : 1.);
					const double b = m ? coefficients[center - m] * std::numbers::sqrt2 : 0.;
					angular[0] += a * dx.real + b * dx.imaginary;
					angular[1] += a * dy.real + b * dy.imaginary;
					angular[2] += a * dz.real + b * dz.imaginary;
				}
			}
			result.gradient_ = scale(linalg::cross(angular, *linalg::try_normalize(d)), 1 / length);
			if (!detail::finite(result.gradient_))
				return std::unexpected(NumericError::out_of_range);
			return result;
		}
		[[nodiscard]] auto value() const noexcept
		{
			return value_;
		}
		[[nodiscard]] auto jvp(const Vector& delta, std::span<const double> dc) const noexcept
			-> std::expected<double, NumericError>
		{
			if (dc.size() != count_)
				return std::unexpected(NumericError::invalid_argument);
			double y = linalg::dot(gradient_, delta);
			for (std::size_t i = 0; i < count_; ++i)
				y += dc[i] * values()[i];
			if (!std::isfinite(y))
				return std::unexpected(NumericError::non_finite);
			return y;
		}
		[[nodiscard]] auto vjp(double seed, std::span<double> dc) const noexcept -> std::expected<Vector, NumericError>
		{
			if (dc.size() != count_)
				return std::unexpected(NumericError::invalid_argument);
			auto d = scale(gradient_, seed);
			if (!detail::finite(d))
				return std::unexpected(NumericError::non_finite);
			for (auto v : values())
				if (!std::isfinite(seed * v))
					return std::unexpected(NumericError::out_of_range);
			for (std::size_t i = 0; i < count_; ++i)
				dc[i] = seed * values()[i];
			return d;
		}

	private:
		Differential(std::size_t count, std::pmr::memory_resource& memory)
			: count_(count), large_(count > 16 ? count : 0, &memory)
		{}
		auto values() noexcept -> std::span<double>
		{
			return count_ <= 16 ? std::span<double>{small_.data(), count_} : std::span<double>{large_};
		}
		auto values() const noexcept -> std::span<const double>
		{
			return count_ <= 16 ? std::span<const double>{small_.data(), count_} : std::span<const double>{large_};
		}
		std::size_t count_;
		std::array<double, 16> small_{};
		std::pmr::vector<double> large_;
		Vector gradient_{};
		double value_{};
	};
} // namespace almond::math::sh
