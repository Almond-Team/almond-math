#pragma once

#include <algorithm>
#include <map>
#include <set>
#include <span>
#include <vector>

#include "almond/math/fractals/cells.hpp"

namespace almond::math::fractals::recursive
{
	template <size_t N>
	struct Instance
	{
		Path path;
		Cell<N> cell;
	};
	template <size_t N, class Rule>
	struct Hierarchy
	{
		Rule rule;
		unsigned level;
		std::vector<Cell<N>> transforms;
		[[nodiscard]] auto expand(auto&& sink) const -> Traversal
		{
			const auto n = transforms.size();
			Traversal t{0, n};
			for (size_t i = 0; i < n; ++i)
			{
				++t.emitted;
				if (!sink(Instance<N>{{i, level}, transforms[i]}))
					break;
			}
			return t;
		}
		[[nodiscard]] auto at(Path p) const -> Result<Cell<N>>
		{
			if (p.level > level || p.id >= *power(rule.radix, p.level))
				return std::unexpected(NumericError::out_of_range);
			if (p.level == level)
				return transforms[p.id];
			Cell<N> c{};
			for (auto div = *power(rule.radix, p.level); div > 1;)
			{
				div /= rule.radix;
				c = rule(c, (p.id / div) % rule.radix);
			}
			return c;
		}
	};
	template <size_t N, class Rule>
	requires(Rule::radix > 1)
	[[nodiscard]] auto instances(Rule rule, unsigned level, Limits limit, size_t bytes) -> Result<Hierarchy<N, Rule>>
	{
		auto n = power(rule.radix, level, limit.depth);
		Hierarchy<N, Rule> h{rule, level, {}};
		if (!n || *n > limit.objects || *n > bytes / sizeof(Cell<N>) || *n > h.transforms.max_size())
			return std::unexpected(NumericError::out_of_range);
		h.transforms.reserve(*n);
		auto r = cells<N>(rule, level, limit,
		                  [&](Path, Cell<N> c)
		                  {
							  h.transforms.push_back(c);
							  return true;
						  });
		if (!r)
			return std::unexpected(r.error());
		return h;
	}
	struct Surface
	{
		using Key = std::array<std::uint64_t, 3>;
		struct Face
		{
			Path owner;
			std::array<size_t, 4> vertices;
		};
		std::uint64_t denominator{};
		std::vector<Key> vertices;
		std::vector<Face> faces;
	};
	/// All cells must belong to the same grid. Vertex IDs are lattice keys, indices are local.
	[[nodiscard]] inline auto shell(std::span<const Instance<3>> input, size_t max_faces = SIZE_MAX) -> Result<Surface>
	{
		Surface s;
		if (input.empty())
			return s;
		if (input.size() > max_faces / 6)
			return std::unexpected(NumericError::out_of_range);
		s.denominator = input.front().cell.denominator;
		std::set<Surface::Key> occupancy;
		std::set<std::pair<unsigned, std::uint64_t>> ids;
		for (auto& [p, c] : input)
		{
			if (c.denominator != s.denominator ||
			    std::ranges::any_of(c.origin,
			                        [&](auto x)
			                        {
										return x >= s.denominator;
									}) ||
			    !occupancy.insert(c.origin).second || !ids.emplace(p.level, p.id).second)
				return std::unexpected(NumericError::invalid_argument);
		}
		std::map<Surface::Key, size_t> indices;
		for (auto& [p, c] : input)
			for (unsigned k = 0; k < 3; ++k)
				for (unsigned side = 0; side < 2; ++side)
				{
					auto neighbor = c.origin;
					if (side)
						++neighbor[k];
					else
						--neighbor[k];
					if (occupancy.contains(neighbor))
						continue;
					Surface::Face face{p, {}};
					for (unsigned j = 0; j < 4; ++j)
					{
						auto v = c.origin;
						v[k] += side;
						v[(k + 1) % 3] += j == 1 || j == 2;
						v[(k + 2) % 3] += j >= 2;
						auto [it, new_vertex] = indices.try_emplace(v, s.vertices.size());
						if (new_vertex)
							s.vertices.push_back(v);
						face.vertices[side ? j : 3 - j] = it->second;
					}
					s.faces.push_back(face);
				}
		return s;
	}
} // namespace almond::math::fractals::recursive
