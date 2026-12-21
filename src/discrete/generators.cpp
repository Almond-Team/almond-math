#include <numeric>

#include "almond/math/topology/chains.hpp"
namespace almond::math::topology
{
	namespace
	{
		class Forest
		{
			struct Arc
			{
				Id to, edge;
				int sign;
			};
			std::vector<std::vector<Arc>> arcs_;
			std::vector<Id> roots_;
			Id root(Id i)
			{
				while (roots_[i] != i)
				{
					roots_[i] = roots_[roots_[i]];
					i = roots_[i];
				}
				return i;
			}

		public:
			explicit Forest(Id n) : arcs_(n), roots_(n)
			{
				std::iota(roots_.begin(), roots_.end(), Id{});
			}
			bool join(Id id, Edge e)
			{
				auto [a, b] = e;
				auto r = root(a), s = root(b);
				if (r == s)
					return false;
				roots_[r] = s;
				arcs_[a].push_back({b, id, 1});
				arcs_[b].push_back({a, id, -1});
				return true;
			}
			Chain cycle(Id n, Id id, Edge e) const
			{
				auto [a, b] = e;
				Chain out(n);
				out[id] = 1;
				std::vector<Arc> pred(arcs_.size(), Arc{arcs_.size(), 0, 0});
				std::vector<Id> stack{b};
				pred[b].to = b;
				while (!stack.empty())
				{
					auto i = stack.back();
					stack.pop_back();
					for (auto j : arcs_[i])
						if (pred[j.to].to == arcs_.size())
						{
							pred[j.to] = {i, j.edge, j.sign};
							stack.push_back(j.to);
						}
				}
				while (a != b)
				{
					auto prev = pred[a];
					out[prev.edge] = prev.sign;
					a = prev.to;
				}
				return out;
			}
		};
	} // namespace
	Result<Generators> tree_cotree(const Complex& c, bool relative)
	{
		auto report = inspect(c);
		if (!report.valid())
			return std::unexpected(report.defects.front());
		auto boundary = Relative::boundary(c).value();
		auto n = c.count(0), m = c.count(1), f = c.count(2);
		Forest primal(n + 1), dual(f + 1);
		Generators result;
		auto edge = [&](Id i)
		{
			auto ends = c.edge(i);
			if (relative)
				for (auto& x : ends)
					if (boundary.excluded(0, x))
						x = n;
			return ends;
		};
		auto crossing = [&](Id i)
		{
			Edge ends{f, f};
			for (auto b : c.cell(1, i).cofaces)
				ends[b.sign > 0 ? 1 : 0] = b.id;
			return ends;
		};
		for (Id i = 0; i < m; ++i)
		{
			if (relative && boundary.excluded(1, i))
				continue;
			if (primal.join(i, edge(i)))
				result.tree.push_back(i);
			else if (dual.join(i, crossing(i)))
				result.cotree.push_back(i);
			else
				result.generators.push_back(i);
		}
		for (Id i : result.generators)
		{
			result.cycles.push_back(primal.cycle(m, i, edge(i)));
			result.dual_cycles.push_back(dual.cycle(m, i, crossing(i)));
		}
		for (auto& p : result.cycles)
		{
			auto& row = result.intersections.emplace_back();
			for (auto& q : result.dual_cycles)
				row.push_back(std::inner_product(p.begin(), p.end(), q.begin(), std::int64_t{}));
		}
		return result;
	}
} // namespace almond::math::topology
