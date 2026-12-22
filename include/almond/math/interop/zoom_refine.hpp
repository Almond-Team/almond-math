#pragma once

#include "almond/math/fractals/perturbation.hpp"
#include "almond/math/interop/zoom.hpp"

namespace almond::math::fractals::zoom
{
	template <class T, class F>
	[[nodiscard]] auto narrow(numbers::Extension<F, -1> z) -> Result<Delta<T>>
	{
		Delta<T> d{T(z.real), T(z.imaginary)};
		auto ok = [](auto a, T b)
		{
			return a == 0 ? b == 0 : std::isnormal(b);
		};
		if (!ok(z.real, d.real) || !ok(z.imaginary, d.imaginary))
			return std::unexpected(NumericError::out_of_range);
		return d;
	}
	template <unsigned Bits>
	struct Refined
	{
		std::uint32_t id;
		Decision status = Decision::uncertain;
		bool transferred{}, replayed{};
		std::vector<Pair<Bits>> history;
		Scalar<Bits> trap{};
	};
	template <unsigned Bits>
	[[nodiscard]] auto refine(std::uint32_t id, Seed<Bits> input, size_t limit, const Reference<Bits>& first,
	                          size_t replay_bytes, const Reference<Bits>* second = nullptr, size_t at = 0)
		-> Refined<Bits>
	{
		using F = Scalar<Bits>;
		using D = Delta<double>;
		using C = Pair<Bits>;
		Refined<Bits> result{id};
		auto publish = [&](Decision status)
		{
			result.status = status;
			result.trap = norm_squared(result.history[0]);
			for (auto& x : result.history)
				result.trap = std::min(result.trap, norm_squared(x));
			result.trap = sqrt(result.trap);
			return std::move(result);
		};
		auto fallback = [&]()
		{
			result.history.clear();
			if (replay_bytes)
			{
				auto high = direct(input, limit, replay_bytes);
				if (high)
				{
					result.replayed = true;
					result.history = std::move(high->history);
					return publish(high->escaped ? Decision::escaped : Decision::budget);
				}
			}
			return std::move(result);
		};
		if (second && at > limit)
			return fallback();
		auto dz = input.z - first.seed.z, dc = input.c - first.seed.c;
		double error = 0;
		for (unsigned pass = 0; pass < (second ? 2u : 1u); ++pass)
		{
			auto& ref = pass ? *second : first;
			size_t begin = pass ? at : 0, end = second && !pass ? at : limit;
			if (begin >= ref.history.size())
				return fallback();
			auto a = narrow<double>(dz), b = narrow<double>(dc);
			if (!a || !b)
				return fallback();
			std::vector<D> table;
			for (size_t i = begin; i <= end && i < ref.history.size(); ++i)
			{
				auto v = narrow<double>(ref.history[i]);
				if (!v)
					return fallback();
				table.push_back(*v);
			}
			auto r = perturb<double>(
				id, table, *a, *b, end - begin,
				[&](size_t i, D x)
				{
					if (!pass || i)
						result.history.emplace_back(F(x.real), F(x.imaginary));
				},
				error);
			if (r.status == Decision::uncertain)
				return fallback();
			if (r.status == Decision::escaped || !second || pass)
				return publish(r.status);
			if (at >= second->history.size())
				return fallback();
			auto shift = first.history[at] - second->history[at];
			dz = shift + C{F(r.dz.real), F(r.dz.imaginary)};
			dc = (first.seed.c - second->seed.c) + dc;
			error = r.error;
			result.transferred = true;
		}
		return fallback();
	}
} // namespace almond::math::fractals::zoom
