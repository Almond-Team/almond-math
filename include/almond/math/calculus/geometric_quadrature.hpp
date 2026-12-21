#pragma once
#include "almond/math/calculus/integration.hpp"
#include "almond/math/calculus/quadrature.hpp"

namespace almond::math::calculus
{
	namespace quadrature::engine
	{
		template <class C>
		using Patch = Box<C::DomainType::dimension, typename C::Scalar>;
		template <bool Oriented, class C, class F>
		auto patches(const C& chart, std::span<const Patch<C>> boxes, F& f, Options<typename C::Scalar> options)
		{
			using T = typename C::Scalar;
			using Pair = Element<VectorSpace<2>, T>;
			constexpr auto N = C::DomainType::dimension;
			struct Cell
			{
				Patch<C> bounds;
				T sign = 1;
				std::size_t axis{};
			};
			Report<T, T> r{options.rule};
			if (!options.breaks.empty() || !valid(T{}, T{1}, options))
				return r;
			std::vector<Cell> parts;
			for (auto b : boxes)
			{
				Cell c{b};
				bool empty = false;
				for (std::size_t i = 0; i < N; ++i)
				{
					auto &a = c.bounds.from[i], &z = c.bounds.to[i];
					if (!valid(a, z, options))
						return r;
					if (z < a)
					{
						std::swap(a, z);
						if constexpr (Oriented)
							c.sign = -c.sign;
					}
					empty |= a == z;
				}
				if (!empty)
					parts.push_back(c);
			}
			const bool sampled = options.rule <= Rule::gauss5;
			auto evaluate = [&](Cell cell)
			{
				std::array<T, N> u{};
				auto value = [&](T)
				{
					auto p = point(chart, u);
					if constexpr (Oriented)
					{
						auto j = chart.differential(p);
						if (!j)
							throw Failure{Status::domain};
						return cell.sign * exterior::pullback(*j, f(chart.formula(p.components())))[0];
					}
					else
					{
						auto frame = coordinates::prepare_frame(chart, p);
						if (!frame)
							throw Failure{Status::domain};
						return frame->density * f(chart.formula(p.components()));
					}
				};
				// Integrate both tensor products at once, counting only leaf samples.
				auto visit = [&](auto& self, std::size_t d) -> Pair
				{
					auto inner = [&](T x) -> Pair
					{
						u[d] = x;
						if (d + 1 < N)
							return self(self, d + 1);
						const T y = sample(r, options, value, x);
						return linalg::make_vec<T>(y, y);
					};
					T a = cell.bounds.from[d], b = cell.bounds.to[d];
					if (sampled)
					{
						auto p = fixed(a, b, inner, options);
						if (!p)
							throw Failure{p.status};
						return p.value;
					}
					auto [lo, hi] = pair(options.rule, a, b, inner);
					return linalg::make_vec<T>(lo[0], hi[1]);
				};
				auto y = visit(visit, 0);
				return std::pair{y[0], y[1]};
			};
			auto split = [](Cell cell)
			{
				auto d = cell.axis;
				cell.axis = (d + 1) % N;
				auto next = cell;
				T a = cell.bounds.from[d], b = cell.bounds.to[d], mid = std::midpoint(a, b);
				if (mid == a || mid == b)
					throw Failure{Status::roundoff};
				cell.bounds.to[d] = next.bounds.from[d] = mid;
				return std::pair{cell, next};
			};
			try
			{
				control(r, options, parts, evaluate, split, MaxNorm{});
				if (sampled)
				{
					r.status = Status::fixed;
					r.error.reset();
				}
			}
			catch (Failure failure)
			{
				r.status = failure.status;
			}
			catch (local::Failure)
			{
				r.status = Status::domain;
			}
			return r;
		}
	} // namespace quadrature::engine
	template <class C, class F>
	auto integrate_densities(const C& c, std::span<const quadrature::engine::Patch<C>> boxes, F&& f,
	                         quadrature::Options<typename C::Scalar> o = {})
	{
		return quadrature::engine::patches<false>(c, boxes, f, o);
	}
	template <class C, class F>
	auto integrate_forms(const C& c, std::span<const quadrature::engine::Patch<C>> boxes, F&& f,
	                     quadrature::Options<typename C::Scalar> o = {})
	{
		return quadrature::engine::patches<true>(c, boxes, f, o);
	}
} // namespace almond::math::calculus
