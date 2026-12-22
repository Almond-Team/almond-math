#include <map>
#include <numeric>

#include "almond/math/fractals/isosurface.hpp"

namespace almond::math::fractals
{
	namespace
	{
		using GridPoint = std::array<unsigned, 3>;
		using V = linalg::Vec3<double>;
		struct Extractor
		{
			V low, high;
			const IsoField& field;
			IsoOptions options;
			unsigned side;
			IsoSurface mesh;
			std::map<GridPoint, Distance<double>> values;
			std::map<std::pair<GridPoint, GridPoint>, size_t> vertices;
			auto at(GridPoint p) const -> V
			{
				V x{};
				for (unsigned j = 0; j < 3; ++j)
					x[j] = std::lerp(low[j], high[j], double(p[j]) / side);
				return x;
			}
			auto sample(GridPoint p) -> const Distance<double>*
			{
				if (auto i = values.find(p); i != values.end())
					return &i->second;
				if (mesh.samples >= options.probes)
					return nullptr;
				++mesh.samples;
				const auto f = field(at(p));
				if (!f || !f->valid() || f->kind == Guarantee::lower_bound)
					return nullptr;
				return &values.emplace(p, *f).first->second;
			}
			auto vertex(GridPoint a, GridPoint b) -> size_t
			{
				if (b < a)
					std::swap(a, b);
				const auto s = values.at(a).value, t = values.at(b).value;
				if (s == options.level)
					b = a;
				if (t == options.level)
					a = b;
				auto [it, inserted] = vertices.emplace(std::pair{a, b}, mesh.points.size());
				if (inserted)
				{
					auto x = at(a);
					if (a != b)
					{
						const auto y = at(b);
						const auto m = std::max(std::abs(s), std::abs(t));
						const auto weight = (options.level / m - s / m) / (t / m - s / m);
						for (unsigned k = 0; k < 3; ++k)
							x[k] = std::lerp(x[k], y[k], weight);
					}
					mesh.points.push_back(x);
				}
				return it->second;
			}
			void triangle(size_t a, size_t b, size_t c, V direction)
			{
				if (a == b || b == c || a == c)
					return;
				const auto cross = linalg::cross(mesh.points[b] - mesh.points[a], mesh.points[c] - mesh.points[a]);
				const auto alignment = linalg::dot(cross, direction);
				if (alignment == 0)
					return;
				if (alignment < 0)
					std::swap(b, c);
				mesh.faces.push_back({a, b, c});
			}
			void tetrahedron(std::array<GridPoint, 4> corners)
			{
				std::array<GridPoint, 4> neg{}, pos{};
				unsigned n = 0, p = 0;
				for (auto x : corners)
					if (values.at(x).value < options.level)
						neg[n++] = x;
					else
						pos[p++] = x;
				if (!n || !p)
					return;
				const V direction = at(pos[0]) - at(neg[0]);
				if (n == 3)
				{
					std::swap(neg, pos);
					n = 1;
				}
				if (n == 1)
				{
					const auto a = vertex(neg[0], pos[0]), b = vertex(neg[0], pos[1]), c = vertex(neg[0], pos[2]);
					triangle(a, b, c, direction);
				}
				else
				{
					const auto a = vertex(neg[0], pos[0]), b = vertex(neg[0], pos[1]);
					const auto c = vertex(neg[1], pos[1]), d = vertex(neg[1], pos[0]);
					triangle(a, b, c, direction);
					triangle(a, c, d, direction);
				}
			}
			void visit(GridPoint origin, unsigned width, unsigned depth)
			{
				const auto cells = std::uint64_t(width) * width * width;
				if (mesh.visited >= options.nodes)
				{
					mesh.unresolved += cells;
					return;
				}
				++mesh.visited;
				auto corner = [&](unsigned mask, unsigned delta)
				{
					auto p = origin;
					for (unsigned k = 0; k < 3; ++k)
						if (mask & (1u << k))
							p[k] += delta;
					return p;
				};
				const auto first = sample(origin);
				if (!first)
				{
					mesh.unresolved += cells;
					return;
				}
				if (first->kind == Guarantee::signed_distance &&
				    std::abs(first->value - options.level) > linalg::length(at(corner(7, width)) - at(origin)))
				{
					mesh.pruned += cells;
					return;
				}
				if (width > 1)
				{
					if (depth >= options.depth_budget)
					{
						mesh.unresolved += cells;
						return;
					}
					for (unsigned i = 0; i < 8; ++i)
						visit(corner(i, width / 2), width / 2, depth + 1);
					return;
				}
				std::array<GridPoint, 8> corners{};
				unsigned below = 0;
				for (unsigned i = 0; i < 8; ++i)
				{
					corners[i] = corner(i, 1);
					auto d = sample(corners[i]);
					if (!d)
					{
						++mesh.unresolved;
						return;
					}
					below += d->value < options.level;
				}
				if (below && below != 8)
				{
					// Reserve the worst case for a cell before writing any triangles.
					if (options.triangles - mesh.faces.size() < 12)
					{
						++mesh.unresolved;
						return;
					}
					std::array<unsigned, 3> axes{1, 2, 4};
					do
					{
						tetrahedron({corners[0], corners[axes[0]], corners[axes[0] | axes[1]], corners[7]});
					}
					while (std::next_permutation(axes.begin(), axes.end()));
				}
				++mesh.resolved;
			}
		};
	} // namespace
	auto extract(const geometry::Aabb<double>& box, const IsoField& field, IsoOptions options)
		-> std::expected<IsoSurface, NumericError>
	{
		if (box.empty() || !field || options.depth > 20 || !std::isfinite(options.level))
			return std::unexpected(NumericError::invalid_argument);
		auto a = box.minimum().coordinates(), b = box.maximum().coordinates();
		const auto side = 1u << options.depth;
		for (unsigned j = 0; j < 3; ++j)
		{
			const auto spacing = (b[j] - a[j]) / side;
			if (!std::isfinite(spacing) || !(a[j] + spacing > a[j] && b[j] - spacing < b[j]))
				return std::unexpected(NumericError::ill_conditioned);
		}
		Extractor e{a, b, field, options, side};
		e.visit({}, side, 0);
		return std::move(e.mesh);
	}
} // namespace almond::math::fractals
