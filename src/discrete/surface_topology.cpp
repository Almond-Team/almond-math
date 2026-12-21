#include <set>

#include "almond/math/topology/complex.hpp"
namespace almond::math::topology
{
	bool SurfaceReport::orientable() const
	{
		return std::ranges::all_of(defects,
		                           [](auto d)
		                           {
									   return d.issue == Issue::inconsistent;
								   });
	}
	SurfaceReport inspect(const Complex& c)
	{
		SurfaceReport r;
		if (c.dimension() != 2)
		{
			r.defects.push_back({Issue::dimension});
			return r;
		}
		const auto n = c.count(0);
		r.vertex_component.resize(n, n);
		for (Id i = 0; i < n; ++i)
		{
			if (r.vertex_component[i] == n)
			{
				std::vector<Id> stack{i};
				r.vertex_component[i] = r.components;
				while (!stack.empty())
				{
					Id a = stack.back();
					stack.pop_back();
					for (auto j : c.adjacent(0, a))
						if (r.vertex_component[j] == n)
						{
							r.vertex_component[j] = r.components;
							stack.push_back(j);
						}
				}
				++r.components;
			}
			auto link = c.link(0, i, 1);
			if (link.empty())
			{
				r.defects.push_back({Issue::isolated, 0, i});
				continue;
			}
			std::map<Id, std::vector<Id>> graph;
			for (auto e : link)
			{
				auto [a, b] = c.edge(e);
				graph[a].push_back(b);
				graph[b].push_back(a);
			}
			std::vector<Id> stack{graph.begin()->first};
			while (!stack.empty())
			{
				auto a = stack.back();
				stack.pop_back();
				auto found = graph.find(a);
				if (found != graph.end())
				{
					stack.insert(stack.end(), found->second.begin(), found->second.end());
					graph.erase(found);
				}
			}
			if (!graph.empty())
				r.defects.push_back({Issue::split_fan, 0, i});
		}
		for (Id e = 0; e < c.count(1); ++e)
		{
			auto& f = c.cell(1, e).cofaces;
			if (f.size() > 2)
				r.defects.push_back({Issue::branch, 1, e});
			if (f.size() == 2 && f[0].sign == f[1].sign)
				r.defects.push_back({Issue::inconsistent, 1, e});
		}
		std::vector<int> sign(c.count(2));
		r.corner_order.resize(sign.size(), Face{0, 1, 2});
		for (Id i = 0; i < sign.size(); ++i)
			if (!sign[i])
			{
				sign[i] = 1;
				std::vector<Id> stack{i};
				while (!stack.empty())
				{
					auto a = stack.back();
					stack.pop_back();
					if (sign[a] < 0)
						r.corner_order[a] = {0, 2, 1};
					for (auto e : c.cell(2, a).boundary)
					{
						auto& pair = c.cell(1, e.id).cofaces;
						if (pair.size() != 2)
							continue;
						for (auto b : pair)
							if (b.id != a)
							{
								int wanted = -sign[a] * e.sign * b.sign;
								if (!sign[b.id])
								{
									sign[b.id] = wanted;
									stack.push_back(b.id);
								}
								else if (sign[b.id] != wanted && a < b.id)
									r.defects.push_back({Issue::nonorientable, 1, e.id});
							}
					}
				}
			}
		if (!r.orientable())
			return r;
		std::map<Id, Id> next;
		for (Id i = 0; i < c.count(1); ++i)
		{
			auto& f = c.cell(1, i).cofaces;
			if (f.size() == 1)
			{
				auto [a, b] = c.edge(i);
				if (f[0].sign * sign[f[0].id] < 0)
					std::swap(a, b);
				next.emplace(a, b);
			}
		}
		while (!next.empty())
		{
			auto a = next.begin()->first;
			auto& loop = r.loops.emplace_back();
			do
			{
				loop.push_back(a);
				auto it = next.find(a);
				if (it == next.end())
				{
					r.defects.push_back({Issue::split_fan, 0, a});
					r.loops.clear();
					return r;
				}
				a = it->second;
				next.erase(it);
			}
			while (a != loop.front());
		}
		return r;
	}
	Result<OrientedSurface> orient(const Complex& c)
	{
		auto r = inspect(c);
		for (auto d : r.defects)
			if (d.issue != Issue::inconsistent)
				return std::unexpected(d);
		std::vector<Face> faces;
		for (Id i = 0; i < c.count(2); ++i)
		{
			auto p = r.corner_order[i], f = c.face(i);
			faces.push_back({f[p[0]], f[p[1]], f[p[2]]});
		}
		return OrientedSurface{Complex::surface(c.count(0), faces).value(), std::move(r.corner_order)};
	}
} // namespace almond::math::topology
