#pragma once

#include <vector>

#include "almond/math/interop/multiprecision.hpp"
#include "almond/math/numbers/extension.hpp"

namespace almond::math::fractals::zoom
{
	template <unsigned Bits>
	using Scalar = multiprecision::BigFloat<Bits>;
	template <unsigned Bits>
	using Pair = numbers::Extension<Scalar<Bits>, -1>;
	template <class T>
	using Result = std::expected<T, NumericError>;
	template <unsigned Bits>
	struct View
	{
		Pair<Bits> center;
		Scalar<Bits> scale;
		static auto parse(std::string_view x, std::string_view y, std::string_view extent, unsigned precision = Bits)
			-> Result<View>
		{
			if (precision != Bits)
				return std::unexpected(NumericError::unavailable);
			auto a = multiprecision::from_decimal(x), b = multiprecision::from_decimal(y),
				 s = multiprecision::from_decimal(extent);
			if (!a || !b || !s || *s <= 0)
				return std::unexpected(NumericError::invalid_argument);
			using F = Scalar<Bits>;
			View v{{F(*a), F(*b)}, F(*s)};
			if (!isfinite(v.center.real) || !isfinite(v.center.imaginary) || !isfinite(v.scale) || v.scale == 0)
				return std::unexpected(NumericError::out_of_range);
			return v;
		}
	};
	template <unsigned Bits>
	struct Seed
	{
		Pair<Bits> z, c;
		auto operator==(const Seed&) const -> bool = default;
	};
	template <unsigned Bits>
	struct Reference
	{
		Seed<Bits> seed;
		std::vector<Pair<Bits>> history;
		bool escaped{};
	};
	template <class T>
	auto norm_squared(const numbers::Extension<T, -1>& v) -> T
	{
		return v.real * v.real + v.imaginary * v.imaginary;
	}
	template <unsigned Bits>
	[[nodiscard]] auto direct(Seed<Bits> seed, size_t limit, size_t bytes = SIZE_MAX,
	                          const Reference<Bits>* prefix = nullptr) -> Result<Reference<Bits>>
	{
		Reference<Bits> r{seed};
		if (limit >= bytes / sizeof(Pair<Bits>) || limit >= r.history.max_size())
			return std::unexpected(NumericError::out_of_range);
		r.history.reserve(limit + 1);
		auto z = seed.z;
		if (prefix && prefix->seed == seed && !prefix->history.empty())
		{
			const size_t n = std::min(prefix->history.size(), limit + 1);
			r.history.assign(prefix->history.begin(), prefix->history.begin() + n);
			r.escaped = prefix->escaped && n == prefix->history.size();
			if (r.escaped || n == limit + 1)
				return r;
			z = r.history.back() * r.history.back() + seed.c;
		}
		if (!isfinite(norm_squared(seed.c)))
			return std::unexpected(NumericError::non_finite);
		for (;;)
		{
			auto d = norm_squared(z);
			if (!isfinite(d))
				return std::unexpected(NumericError::non_finite);
			r.history.push_back(z);
			r.escaped = d > 4;
			if (r.escaped || r.history.size() > limit)
				return r;
			z = z * z + seed.c;
		}
	}
} // namespace almond::math::fractals::zoom
