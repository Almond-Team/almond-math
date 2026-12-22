#pragma once

#include <optional>

#include "almond/math/fractals/complex_maps.hpp"
#include "almond/math/linalg/matrix.hpp"

namespace almond::math::fractals
{
	enum class DifferentialError
	{
		nonsmooth,
		unsupported,
		nonfinite,
		invalid_value
	};

	template <class T>
	struct EscapeChannels
	{
		T smooth, potential;
	};

	template <class T, class O>
	[[nodiscard]] auto characteristics(const PowerResult<T, O>& result) -> std::optional<EscapeChannels<T>>
	{
		const auto& r = result.orbit;
		if (r.stop != dynamics::Stop::escaped || !r.last || result.map.exponent() < 2)
			return {};
		const T radius = std::hypot(r.last->real, r.last->imaginary);
		if (!(radius > 1) || !std::isfinite(radius))
			return {};
		const auto log_degree = std::log(T(result.map.exponent()));
		const auto log_radius = std::log(radius);
		const auto n = static_cast<T>(r.index);
		return EscapeChannels<T>{n + T{1} - std::log(log_radius) / log_degree, log_radius * std::exp(-n * log_degree)};
	}

	template <class T>
	struct Variation
	{
		dynamics::Checked<Memory<T>> value;
		std::expected<Memory<T>, DifferentialError> tangent;
	};

	/// The variation of c is independent of the variation of the initial state.
	template <class T>
	[[nodiscard]] auto variation(const Operation<T>& operation, Memory<T> state, Memory<T> direction,
	                             numbers::Complex<T> dc = {}) -> Variation<T>
	{
		using C = numbers::Complex<T>;
		using enum DifferentialError;
		const Sequence<T> sequence{{&operation, 1}};
		auto value = sequence.step(state, 0, 0);
		if (!value || !numbers::is_finite(value->z))
			return {std::unexpected(value ? dynamics::Fault::nonfinite : value.error()),
			        std::unexpected(invalid_value)};
		auto z = state.z, dz = direction.z;
		C result{};
		if (const auto* p = std::get_if<Power<T>>(&operation))
		{
			if (p->family == PowerMap::burning_ship)
			{
				if (z.real == 0 || z.imaginary == 0)
					return {value, std::unexpected(nonsmooth)};
				if (z.real < 0)
					dz.real = -dz.real;
				if (z.imaginary < 0)
					dz.imaginary = -dz.imaginary;
				z = {std::abs(z.real), std::abs(z.imaginary)};
			}
			if (p->family == PowerMap::tricorn || p->family == PowerMap::multicorn)
			{
				z = numbers::conjugate(z);
				dz = numbers::conjugate(dz);
			}
			auto power = numbers::try_powi(z, p->exponent() - 1);
			if (!power)
				return {value, std::unexpected(nonfinite)};
			result = T(p->exponent()) * *power * dz + dc;
		}
		else
		{
			const auto& f = std::get<Formula<T>>(operation);
			using enum ComplexMap;
			switch (f.family)
			{
				case phoenix:
					result = T{2} * z * dz + dc + f.weight * direction.previous;
					break;
				case rational_julia:
					{
						auto a = numbers::try_solve_right(z - f.pole, f.weight);
						if (!a)
							return {value, std::unexpected(nonfinite)};
						auto b = numbers::try_solve_right(z - f.pole, *a * dz);
						if (!b)
							return {value, std::unexpected(nonfinite)};
						result = T{2} * z * dz + dc - *b;
						break;
					}
				case magnet:
					{
						const auto b = T{2} * z + f.c - C{2};
						auto q = numbers::try_solve_right(b, z * z + f.c - C{1});
						if (!q)
							return {value, std::unexpected(nonfinite)};
						auto dq = numbers::try_solve_right(b, T{2} * z * dz + dc - *q * (T{2} * dz + dc));
						if (!dq)
							return {value, std::unexpected(nonfinite)};
						result = T{2} * *q * *dq;
						break;
					}
				case sine:
				case cosine:
				case exponential:
					{
						auto derivative = f.family == sine   ? numbers::try_cos(z) :
						                  f.family == cosine ? numbers::try_sin(z) :
						                                       numbers::try_exp(z);
						if (!derivative)
							return {value, std::unexpected(nonfinite)};
						result = (f.family == cosine ? -*derivative : *derivative) * dz + dc;
						break;
					}
				default:
					return {value, std::unexpected(unsupported)};
			}
		}
		if (!numbers::is_finite(result) || !numbers::is_finite(direction.z))
			return {value, std::unexpected(nonfinite)};
		return {value, Memory<T>{result, direction.z}};
	}

	/// Input columns are Re/Im pairs of z, previous and c. Output rows are z' and z.
	template <class T>
	[[nodiscard]] auto step_jacobian(const Operation<T>& op, Memory<T> state)
		-> std::expected<linalg::LinearMap<VectorSpace<6>, VectorSpace<4>, T>, DifferentialError>
	{
		linalg::LinearMap<VectorSpace<6>, VectorSpace<4>, T> result{};
		for (std::size_t k = 0; k < 6; ++k)
		{
			using C = numbers::Complex<T>;
			const C axis = k % 2 ? C{0, 1} : C{1};
			auto v = variation(op, state, Memory<T>{k < 2 ? axis : C{}, k / 2 == 1 ? axis : C{}}, k >= 4 ? axis : C{});
			if (!v.tangent)
				return std::unexpected(v.tangent.error());
			result(0, k) = v.tangent->z.real;
			result(1, k) = v.tangent->z.imaginary;
			result(2, k) = v.tangent->previous.real;
			result(3, k) = v.tangent->previous.imaginary;
		}
		return result;
	}
} // namespace almond::math::fractals
