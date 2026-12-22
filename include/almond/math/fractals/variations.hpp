#pragma once

#include <numbers>

#include "almond/math/fractals/fold.hpp"
#include "almond/math/fractals/ifs.hpp"
#include "almond/math/numbers/arithmetic.hpp"
#include "almond/math/sampling/philox.hpp"

namespace almond::math::fractals::flame
{
	enum class Kind
	{
		linear,
		sinusoidal,
		spherical,
		swirl,
		horseshoe,
		spiral,
		hyperbolic,
		polar,
		disc,
		heart,
		diamond,
		bent,
		waves,
		fisheye,
		popcorn,
		julia,
		julian,
		julia_scope,
		mobius,
		blur,
		gaussian_blur,
		noise,
		curl,
		fan,
		rings,
		blob,
		pdj,
		quaternion,
		inversion,
		reflection
	};
	struct Traits
	{
		unsigned dimension, parameters, draws;
		bool weight_inside = false;
	};
	[[nodiscard]] constexpr auto traits(Kind kind) noexcept -> Traits
	{
		using enum Kind;
		switch (kind)
		{
			case linear:
				return {0, 0, 0};
			case waves:
			case pdj:
				return {2, 4, 0};
			case popcorn:
			case curl:
			case fan:
				return {2, 2, 0};
			case julia:
				return {2, 0, 1};
			case julian:
			case julia_scope:
				return {2, 2, 1};
			case mobius:
				return {2, 8, 0};
			case blur:
			case noise:
				return {2, 0, 2};
			case gaussian_blur:
				return {2, 0, 5};
			case rings:
				return {2, 1, 0};
			case blob:
				return {2, 3, 0};
			case quaternion:
				return {4, 4, 0};
			case inversion:
				return {3, 1, 0};
			case reflection:
				return {3, 4, 0};
			default:
				return {2, 0, 0};
		}
	}
	template <class T>
	struct Variation
	{
		Kind kind;
		T weight = 1;
		std::array<T, 8> p{};
		[[nodiscard]] auto valid(size_t dimension) const -> bool
		{
			const auto meta = traits(kind);
			if (unsigned(kind) > unsigned(Kind::reflection) || (meta.dimension && dimension != meta.dimension) ||
			    !std::isfinite(weight))
				return false;
			for (unsigned k = 0; k < meta.parameters; ++k)
				if (!std::isfinite(p[k]))
					return false;
			using enum Kind;
			switch (kind)
			{
				case julian:
				case julia_scope:
					return p[0] != 0 && std::trunc(p[0]) == p[0] && std::abs(p[0]) <= 65536;
				case waves:
					return p[2] != 0 && p[3] != 0;
				case rings:
				case fan:
					return p[0] != 0;
				case inversion:
					return p[0] > 0;
				case reflection:
					return p[0] != 0 || p[1] != 0 || p[2] != 0;
				default:
					return true;
			}
		}
	};

	using Draws = std::array<std::uint32_t, 5>;

	template <class T, size_t N>
	[[nodiscard]] auto vary(const Variation<T>& variation, linalg::Vec<T, N> point, const Draws& words = {})
		-> std::expected<linalg::Vec<T, N>, NumericError>
	{
		using enum Kind;
		using V = linalg::Vec<T, N>;
		using C = numbers::Complex<T>;
		const auto& [kind, weight, p] = variation;
		if (!variation.valid(N))
			return std::unexpected(NumericError::invalid_argument);
		if (!detail::finite(point))
			return std::unexpected(NumericError::non_finite);
		V out{};
		if (kind == linear)
			out = point;
		else if constexpr (N == 4)
		{
			const linalg::Quat<T> q{point};
			out = (q * q + linalg::Quat<T>{p[0], p[1], p[2], p[3]}).coefficients();
		}
		else if constexpr (N == 3)
		{
			if (kind == inversion)
			{
				const auto value = Fold<T>{Transform3::inversion, p[0]}(point);
				if (!value)
					return std::unexpected(value.error());
				out = *value;
			}
			else
			{
				const auto n = linalg::try_normalize(linalg::make_vec(p[0], p[1], p[2]));
				if (!n)
					return std::unexpected(n.error());
				out = point - scale(*n, 2 * (linalg::dot(*n, point) - p[3]));
			}
		}
		else if constexpr (N == 2)
		{
			constexpr T pi = std::numbers::pi_v<T>;
			const T x = point[0], y = point[1], rr = x * x + y * y, r = std::hypot(x, y);
			const T angle = r ? std::atan2(x, y) : T{};
			const auto vec = [](T a, T b)
			{
				return linalg::make_vec(a, b);
			};
			const auto polar_xy = [&](T radius, T phase)
			{
				return vec(radius * std::cos(phase), radius * std::sin(phase));
			};
			const auto random = [&](size_t i)
			{
				return T(sampling::open_unit_interval(words[i]));
			};
			const auto pole = std::unexpected(NumericError::singular);
			switch (kind)
			{
				case sinusoidal:
					out = vec(std::sin(x), std::sin(y));
					break;
				case spherical:
					if (!rr)
						return pole;
					out = point / rr;
					break;
				case swirl:
					out = vec(x * std::sin(rr) - y * std::cos(rr), x * std::cos(rr) + y * std::sin(rr));
					break;
				case horseshoe:
					if (r)
						out = vec((x - y) * (x + y) / r, 2 * x * y / r);
					break;
				case spiral:
					if (!r)
						return pole;
					out = vec((y / r + std::sin(r)) / r, (x / r - std::cos(r)) / r);
					break;
				case hyperbolic:
					if (!r)
						return pole;
					out = vec(x / rr, y);
					break;
				case polar:
					if (!r)
						return pole;
					out = vec(angle / pi, r - 1);
					break;
				case disc:
					if (!r)
						return pole;
					out = vec(std::sin(pi * r) * angle / pi, std::cos(pi * r) * angle / pi);
					break;
				case heart:
					out = vec(r * std::sin(r * angle), -r * std::cos(r * angle));
					break;
				case diamond:
					if (!r)
						return pole;
					out = vec(x / r * std::cos(r), y / r * std::sin(r));
					break;
				case bent:
					out = vec(x < 0 ? 2 * x : x, y < 0 ? y / 2 : y);
					break;
				case waves:
					out = vec(x + p[0] * std::sin(y / (p[2] * p[2])), y + p[1] * std::sin(x / (p[3] * p[3])));
					break;
				case fisheye:
					out = vec(2 * y / (1 + r), 2 * x / (1 + r));
					break;
				case popcorn:
					out = vec(x + p[0] * std::sin(std::tan(3 * y)), y + p[1] * std::sin(std::tan(3 * x)));
					break;
				case julia:
					out = polar_xy(std::sqrt(r), angle / 2 + (words[0] & 1 ? pi : 0));
					break;
				case julian:
				case julia_scope:
					{
						if (!r && p[1] / p[0] <= 0)
							return pole;
						const unsigned k = unsigned(random(0) * std::abs(p[0]));
						const T phi = r ? std::atan2(y, x) : T{};
						out = polar_xy(std::pow(r, p[1] / p[0]),
						               (2 * pi * k + (kind == julia_scope && (k & 1) ? -phi : phi)) / p[0]);
						break;
					}
				case mobius:
				case curl:
					{
						const C z{x, y};
						const C u = kind == curl ? z : C{p[0], p[1]} * z + C{p[2], p[3]};
						const C d = kind == curl ? C{1} + p[0] * z + p[1] * (z * z) : C{p[4], p[5]} * z + C{p[6], p[7]};
						if (d == C{})
							return pole;
						const auto value = numbers::try_solve_right(d, u);
						if (!value)
							return std::unexpected(value.error());
						out = vec(value->real, value->imaginary);
						break;
					}
				case blur:
				case gaussian_blur:
				case noise:
					{
						const T radius =
							kind == gaussian_blur ? random(1) + random(2) + random(3) + random(4) - 2 : random(1);
						out = polar_xy(radius, 2 * pi * random(0));
						if (kind == noise)
						{
							out[0] *= x;
							out[1] *= y;
						}
						break;
					}
				case fan:
					{
						const auto d = pi * p[0] * p[0];
						out = polar_xy(r, angle + (std::fmod(angle + p[1], d) > d / 2 ? -d / 2 : d / 2));
						break;
					}
				case rings:
					{
						const auto d = p[0] * p[0];
						if (r)
							out = polar_xy(std::fmod(r + d, 2 * d) - d + r * (1 - d), angle);
						break;
					}
				case blob:
					out = scale(point, p[0] + (p[1] - p[0]) * (T{.5} + T{.5} * std::sin(p[2] * angle)));
					break;
				case pdj:
					out = vec(std::sin(p[0] * y) - std::cos(p[1] * x), std::sin(p[2] * x) - std::cos(p[3] * y));
					break;
				default:
					return std::unexpected(NumericError::invalid_argument);
			}
		}
		out = scale(out, weight);
		if (!detail::finite(out))
			return std::unexpected(NumericError::out_of_range);
		return out;
	}
} // namespace almond::math::fractals::flame
