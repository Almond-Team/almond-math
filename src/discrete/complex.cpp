#include <atomic>
#include <set>

#include "almond/math/topology/complex.hpp"
namespace almond::math::topology
{
	namespace
	{
		Revision next_revision()
		{
			static std::atomic<Revision> id{0};
			return ++id;
		}
		int canonical(Tet& v, Id k)
		{
			int sign = 1;
			for (Id i = 1; i <= k; ++i)
				for (Id j = i; j > 0 && v[j] < v[j - 1]; --j)
				{
					std::swap(v[j], v[j - 1]);
					sign = -sign;
				}
			return sign;
		}
	} // namespace
	Result<Complex> Complex::build(Id n, Id dim, std::span<const Tet> top)
	{
		Complex c;
		c.dimension_ = dim;
		c.revision_ = next_revision();
		if (n > c.levels_[0].cells.max_size())
			return std::unexpected(Defect{Issue::overflow});
		for (Id i = 0; i < n; ++i)
		{
			Tet v{i};
			c.levels_[0].lookup.emplace(v, i);
			c.levels_[0].cells.push_back(Cell{v, 1, {}, {}});
		}
		auto& level = c.levels_[dim];
		std::set<Id> singles;
		for (Id i = 0; i < top.size(); ++i)
		{
			auto key = top[i];
			int sign = canonical(key, dim);
			if (key[dim] >= n)
				return std::unexpected(Defect{Issue::index, dim, i});
			for (Id j = 1; j <= dim; ++j)
				if (key[j] == key[j - 1])
					return std::unexpected(Defect{Issue::repeat, dim, i});
			if (dim == 0)
			{
				if (!singles.insert(key[0]).second)
					return std::unexpected(Defect{Issue::duplicate, dim, i});
				continue;
			}
			if (!level.lookup.emplace(key, i).second)
				return std::unexpected(Defect{Issue::duplicate, dim, i});
			level.cells.push_back(Cell{top[i], sign, {}, {}});
		}
		for (Id k = dim; k > 0; --k)
		{
			auto& below = c.levels_[k - 1];
			for (Id i = 0; i < c.count(k); ++i)
			{
				auto& cell = c.levels_[k].cells[i];
				for (Id drop = 0; drop <= k; ++drop)
				{
					Tet key{};
					Id l = 0;
					for (Id j = 0; j <= k; ++j)
						if (j != drop)
							key[l++] = cell.vertices[j];
					auto sign = canonical(key, k - 1) * (drop % 2 ? -1 : 1);
					auto [it, new_cell] = below.lookup.emplace(key, below.cells.size());
					if (new_cell)
						below.cells.push_back(Cell{key, 1, {}, {}});
					cell.boundary.push_back({it->second, sign});
					below.cells[it->second].cofaces.push_back({i, sign});
				}
			}
		}
		return c;
	}
	Result<Incidence> Complex::find(std::span<const Id> vertices) const
	{
		if (vertices.empty() || vertices.size() > dimension_ + 1)
			return std::unexpected(Defect{Issue::dimension});
		Id k = vertices.size() - 1;
		Tet key{};
		std::copy(vertices.begin(), vertices.end(), key.begin());
		auto s = canonical(key, k);
		auto& lookup = levels_[k].lookup;
		auto it = lookup.find(key);
		if (it == lookup.end())
			return std::unexpected(Defect{Issue::index, k});
		return Incidence{it->second, s * cell(k, it->second).orientation};
	}
	Result<Complex> Complex::reversed(Id k, Id id) const
	{
		if (!k || id >= count(k))
			return std::unexpected(Defect{Issue::index, k, id});
		auto c = *this;
		c.revision_ = next_revision();
		auto& v = c.levels_[k].cells[id];
		v.orientation *= -1;
		std::swap(v.vertices[0], v.vertices[1]);
		std::swap(v.boundary[0], v.boundary[1]);
		for (auto& i : v.boundary)
		{
			i.sign *= -1;
			for (auto& j : c.levels_[k - 1].cells[i.id].cofaces)
				if (j.id == id)
					j.sign *= -1;
		}
		for (auto& i : v.cofaces)
		{
			i.sign *= -1;
			for (auto& j : c.levels_[k + 1].cells[i.id].boundary)
				if (j.id == id)
					j.sign *= -1;
		}
		return c;
	}
	std::vector<Id> Complex::adjacent(Id k, Id id) const
	{
		std::set<Id> result;
		auto& c = cell(k, id);
		for (auto i : k ? c.boundary : c.cofaces)
			for (auto j : k ? cell(k - 1, i.id).cofaces : cell(1, i.id).boundary)
				if (j.id != id)
					result.insert(j.id);
		return {result.begin(), result.end()};
	}
	std::vector<Id> Complex::star(Id k, Id id, Id degree) const
	{
		if (degree < k || degree > dimension_ || id >= count(k))
			return {};
		std::set<Id> current{id};
		while (k < degree)
		{
			std::set<Id> next;
			for (auto a : current)
				for (auto b : cell(k, a).cofaces)
					next.insert(b.id);
			current.swap(next);
			++k;
		}
		return {current.begin(), current.end()};
	}
	std::vector<Id> Complex::link(Id k, Id id, Id degree) const
	{
		if (k >= dimension_ || degree >= dimension_ - k)
			return {};
		std::vector<Id> out;
		auto v = cell(k, id).vertices;
		for (auto a : star(k, id, k + degree + 1))
		{
			auto u = cell(k + degree + 1, a).vertices;
			Tet diff{};
			Id n = 0;
			for (Id i = 0; i < k + degree + 2; ++i)
				if (std::find(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(k + 1), u[i]) ==
				    v.begin() + static_cast<std::ptrdiff_t>(k + 1))
					diff[n++] = u[i];
			out.push_back(find(std::span{diff}.first(n))->id);
		}
		return out;
	}
} // namespace almond::math::topology
