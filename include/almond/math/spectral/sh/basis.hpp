#pragma once

#include <array>
#include <limits>
#include <numbers>
#include <span>

#include "almond/math/geometry/roles.hpp"

namespace almond::math::sh
{
	[[nodiscard]] constexpr auto size(std::size_t degree) noexcept -> std::expected<std::size_t, NumericError>
	{
		const std::size_t bands = degree + 1;
		if (!bands || bands > std::numeric_limits<std::size_t>::max() / bands)
			return std::unexpected(NumericError::out_of_range);
		return bands * bands;
	}

	[[nodiscard]] constexpr auto index(std::size_t l, std::ptrdiff_t m) noexcept
		-> std::expected<std::size_t, NumericError>
	{
		if (!size(l) || m < -static_cast<std::ptrdiff_t>(l) || m > static_cast<std::ptrdiff_t>(l))
			return std::unexpected(NumericError::out_of_range);
		return l * l + static_cast<std::size_t>(static_cast<std::ptrdiff_t>(l) + m);
	}

	namespace basis_detail
	{
		// Orthonormal real harmonics, Condon-Shortley phase. Input is a unit vector.
		template <class T>
		constexpr auto polynomial(T x, T y, T z) noexcept -> std::array<T, 16>
		{
			return {T{0.28209479177387814347},
			        -T{0.48860251190291992159} * y,
			        T{0.48860251190291992159} * z,
			        -T{0.48860251190291992159} * x,
			        T{1.0925484305920790705} * x * y,
			        -T{1.0925484305920790705} * y * z,
			        T{0.31539156525252000603} * (T{3} * z * z - T{1}),
			        -T{1.0925484305920790705} * x * z,
			        T{0.54627421529603953527} * (x * x - y * y),
			        -T{0.59004358992664351035} * y * (T{3} * x * x - y * y),
			        T{2.8906114426405540554} * x * y * z,
			        -T{0.45704579946446573616} * y * (T{5} * z * z - T{1}),
			        T{0.37317633259011539141} * z * (T{5} * z * z - T{3}),
			        -T{0.45704579946446573616} * x * (T{5} * z * z - T{1}),
			        T{1.4453057213202770277} * z * (x * x - y * y),
			        -T{0.59004358992664351035} * x * (x * x - T{3} * y * y)};
		}
	} // namespace basis_detail

	template <class Frame>
	[[nodiscard]] auto low_basis(geometry::Direction<double, Frame> direction) noexcept
		-> std::expected<std::array<double, 16>, NumericError>
	{
		auto unit = linalg::try_normalize(direction.coordinates());
		if (!unit)
			return std::unexpected(unit.error());
		return basis_detail::polynomial((*unit)[0], (*unit)[1], (*unit)[2]);
	}

	/// Normalized Legendre recurrence down each order. Scaled diagonals retain recoverable tiny terms near poles.
	template <class Frame>
	[[nodiscard]] auto basis(std::size_t degree, geometry::Direction<double, Frame> direction,
	                         std::span<double> out) noexcept -> std::expected<void, NumericError>
	{
		auto n = size(degree);
		if (!n || out.size() < *n)
			return std::unexpected(NumericError::out_of_range);
		auto unit = linalg::try_normalize(direction.coordinates());
		if (!unit)
			return std::unexpected(unit.error());
		const auto& d = *unit;
		const double r = std::hypot(d[0], d[1]);
		const double x = r == 0 ? 1 : d[0] / r, y = r == 0 ? 0 : d[1] / r;
		double re = 1, im = 0, diagonal = .5 / std::sqrt(std::numbers::pi);
		int diagonal_exponent = 0;
		for (std::size_t m = 0; m <= degree; ++m)
		{
			const double order = static_cast<double>(m);
			if (m)
			{
				const double next = re * x - im * y;
				im = re * y + im * x;
				re = next;
				diagonal *= -std::sqrt((2 * order + 1) / (2 * order)) * (m == 1 ? std::numbers::sqrt2 : 1.) * r;
				if (std::abs(diagonal) < 0x1p-400 && diagonal != 0 && diagonal_exponent > -1000000000)
				{
					diagonal *= 0x1p400;
					diagonal_exponent -= 400;
				}
			}
			double prev = 0, value = diagonal;
			int exponent = diagonal_exponent;
			for (std::size_t l = m; l <= degree; ++l)
			{
				if (l > m)
				{
					const double ell = static_cast<double>(l), den = (ell - order) * (ell + order);
					const double a = std::sqrt((4 * ell * ell - 1) / den);
					const double b =
						l == m + 1 ?
							0 :
							std::sqrt((2 * ell + 1) * (ell - 1 - order) * (ell - 1 + order) / ((2 * ell - 3) * den));
					const double next = a * d[2] * value - b * prev;
					prev = value;
					value = next;
					if (exponent < 0 && std::abs(value) > 0x1p400)
					{
						prev *= 0x1p-400;
						value *= 0x1p-400;
						exponent += 400;
					}
				}
				const auto base = l * (l + 1);
				const auto amplitude = exponent == 0 ? value : std::scalbn(value, exponent);
				out[base + m] = amplitude * re;
				if (m)
					out[base - m] = amplitude * im;
			}
		}
		return {};
	}
} // namespace almond::math::sh
