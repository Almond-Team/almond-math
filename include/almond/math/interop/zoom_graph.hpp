#pragma once

#include "almond/math/graph.hpp"
#include "almond/math/interop/zoom.hpp"

namespace almond::math::graph
{
	template <unsigned Bits>
	struct CacheBytes<fractals::zoom::Reference<Bits>>
	{
		static auto measure(const fractals::zoom::Reference<Bits>& value) noexcept -> size_t
		{
			return internal::container_bytes(sizeof(value), value.history.capacity(),
			                                 sizeof(fractals::zoom::Pair<Bits>));
		}
	};
} // namespace almond::math::graph

namespace almond::math::fractals::zoom
{
	struct Budget
	{
		size_t limit, bytes = SIZE_MAX;
	};
	template <unsigned Bits>
	struct Ports
	{
		graph::Port<Seed<Bits>> seed;
		graph::Port<Reference<Bits>> prefix, reference;
		graph::Port<Budget> budget;
		graph::Port<Scalar<Bits>> angle;
		graph::Port<std::vector<Pair<Bits>>> variation;
	};
	template <unsigned Bits>
	auto record(graph::Recorder& g) -> Ports<Bits>
	{
		using R = Reference<Bits>;
		using F = Scalar<Bits>;
		using C = Pair<Bits>;
		using Values = std::vector<C>;
		auto s = g.input<Seed<Bits>>("center");
		auto p = g.input<R>("compatible prefix");
		auto b = g.input<Budget>("depth and bytes");
		auto a = g.input<F>("angle");
		auto r = g.apply<R>(
			"central orbit",
			[](const Seed<Bits>& seed, const R& prefix, Budget budget) -> std::expected<R, graph::Error>
			{
				auto result = direct(seed, budget.limit, budget.bytes, &prefix);
				if (!result)
					return std::unexpected(graph::Error::domain);
				return std::move(*result);
			},
			s, p, b);
		auto v = g.apply<Values>(
			"Julibrot variation",
			[](const R& ref, const F& theta) -> Values
			{
				C dz{sin(theta)}, dc{cos(theta)};
				Values result;
				result.reserve(ref.history.size());
				for (auto& z : ref.history)
				{
					result.push_back(dz);
					dz = (z * dz) * F(2) + dc;
				}
				return result;
			},
			r, a);
		return {s, p, r, b, a, v};
	}
} // namespace almond::math::fractals::zoom
