#pragma once

#include <array>
#include <cstdint>
#include <expected>
#include <limits>
#include <optional>

#include "almond/math/core/numeric_error.hpp"

namespace almond::math::fractals::recursive
{
	struct Path
	{
		std::uint64_t id{};
		unsigned level{};
		auto operator==(const Path&) const -> bool = default;
		[[nodiscard]] auto parent(std::uint64_t radix) const -> std::optional<Path>
		{
			if (!level || !radix)
				return {};
			return Path{id / radix, level - 1};
		}
	};
	struct Limits
	{
		unsigned depth = 63;
		std::uint64_t objects = UINT64_MAX;
	};
	struct Traversal
	{
		std::uint64_t emitted, total;
		[[nodiscard]] auto complete() const -> bool
		{
			return emitted == total;
		}
	};
	template <class T>
	using Result = std::expected<T, NumericError>;
	constexpr auto power(std::uint64_t radix, unsigned level, unsigned max_depth = 63) -> Result<std::uint64_t>
	{
		if (!radix || level > max_depth || level > 63)
			return std::unexpected(NumericError::out_of_range);
		std::uint64_t n = 1;
		while (level--)
		{
			if (n > UINT64_MAX / radix)
				return std::unexpected(NumericError::out_of_range);
			n *= radix;
		}
		return n;
	}
	template <class State, class Child, class Sink>
	[[nodiscard]] auto traverse(State initial, unsigned level, std::uint64_t radix, Limits limit, Child child,
	                            Sink&& sink) -> Result<Traversal>
	{
		auto n = power(radix, level, limit.depth);
		if (!n)
			return std::unexpected(n.error());
		Traversal report{0, *n};
		auto visit = [&](auto&& self, const State& cell, Path path) -> bool
		{
			if (report.emitted >= limit.objects)
				return false;
			if (path.level == level)
			{
				++report.emitted;
				return sink(path, cell);
			}
			for (std::uint64_t i = 0; i < radix; ++i)
				if (!self(self, child(cell, i), Path{path.id * radix + i, path.level + 1}))
					return false;
			return true;
		};
		visit(visit, initial, {});
		return report;
	}
	template <size_t N>
	struct Cell
	{
		std::array<std::uint64_t, N> origin{};
		std::uint64_t denominator = 1;
		auto operator==(const Cell&) const -> bool = default;
	};
	template <size_t N>
	requires(N == 2 || N == 3)
	struct MiddleThirds
	{
		static constexpr unsigned radix = N == 2 ? 8 : 20;
		static constexpr auto offsets = []
		{
			std::array<std::array<unsigned, N>, radix> result{};
			unsigned n = 0;
			for (unsigned code = 0; code < (N == 2 ? 9 : 27); ++code)
			{
				unsigned value = code, middle = 0;
				std::array<unsigned, N> v{};
				for (auto& x : v)
				{
					x = value % 3;
					value /= 3;
					middle += x == 1;
				}
				if (middle < 2)
					result[n++] = v;
			}
			return result;
		}();
		auto operator()(Cell<N> a, std::uint64_t i) const -> Cell<N>
		{
			a.denominator *= 3;
			for (size_t k = 0; k < N; ++k)
				a.origin[k] = 3 * a.origin[k] + offsets[i][k];
			return a;
		}
	};
	using Menger = MiddleThirds<3>;
	using Carpet = MiddleThirds<2>;
	template <size_t N, class Rule>
	[[nodiscard]] auto cells(Rule rule, unsigned level, Limits limit, auto&& sink) -> Result<Traversal>
	{
		return traverse(Cell<N>{}, level, rule.radix, limit, rule, sink);
	}
} // namespace almond::math::fractals::recursive
