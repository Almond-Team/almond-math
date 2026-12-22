#pragma once

#include "almond/math/fractals/subdivision.hpp"

namespace almond::math::fractals::recursive
{
	template <size_t N>
	requires(N > 0 && N < 64)
	struct Hypercube
	{
		static constexpr auto radix = std::uint64_t{1} << N;
		auto operator()(Cell<N> a, std::uint64_t i) const -> Cell<N>
		{
			a.denominator *= 2;
			for (size_t k = 0; k < N; ++k)
				a.origin[k] = 2 * a.origin[k] + ((i >> k) & 1);
			return a;
		}
	};
	template <size_t N>
	requires(N > 0)
	struct Simplex
	{
		using Vertex = std::array<double, N>;
		std::array<Vertex, N + 1> vertices{};
		static auto unit() -> Simplex
		{
			Simplex s;
			for (size_t i = 0; i < N; ++i)
				s.vertices[i + 1][i] = 1;
			return s;
		}
	};
	template <size_t N>
	struct Sierpinski
	{
		static constexpr auto radix = N + 1;
		auto operator()(const Simplex<N>& s, std::uint64_t i) const -> Simplex<N>
		{
			auto r = s;
			for (auto& v : r.vertices)
				for (size_t k = 0; k < N; ++k)
					v[k] = .5 * (v[k] + s.vertices[i][k]);
			return r;
		}
	};
	using Triangle = Sierpinski<2>;
	using Tetrahedron = Sierpinski<3>;
	template <size_t N>
	struct SimplexSplit
	{
		static constexpr auto radix = N + 1;
		auto operator()(Simplex<N> s, std::uint64_t i) const -> Simplex<N>
		{
			typename Simplex<N>::Vertex center{};
			for (const auto& v : s.vertices)
				for (size_t k = 0; k < N; ++k)
					center[k] += v[k] / (N + 1);
			s.vertices[i] = center;
			return s;
		}
	};
	template <size_t N, class Rule>
	[[nodiscard]] auto simplices(Rule rule, unsigned level, Limits limit, auto&& sink,
	                             Simplex<N> base = Simplex<N>::unit()) -> Result<Traversal>
	{
		return traverse(base, level, rule.radix, limit, rule, sink);
	}
} // namespace almond::math::fractals::recursive
