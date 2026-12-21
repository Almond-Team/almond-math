#include "almond/math/discrete/shape_edges.hpp"
namespace almond::math::discrete
{
	namespace
	{
		Vec rotated(Quaternion q, Vec x)
		{
			return (linalg::conjugate(q) * pure(x) * q).imaginary();
		}
		Quaternion align(Vec a, Vec b)
		{
			auto v = identity_spin() - pure(a) * pure(b);
			if (length(v) > 1e-12)
				return unit(v);
			auto axis = basis_spin(std::abs(a[0]) < .9 ? 1 : 2).imaginary();
			return unit(pure(linalg::cross(axis, a)));
		}
		// Select the remaining rigid rotation by anchored baselines before the constrained projection.
		void orient(const Complex& c, const ShapeProblem& p, FrameProjection& r)
		{
			if (p.anchors.size() < 2)
				return;
			auto report = inspect(c);
			std::vector<std::vector<Anchor>> groups(report.components);
			for (auto a : p.anchors)
				groups[report.vertex_component[a.vertex]].push_back(a);
			std::vector<Quaternion> rotations(groups.size(), identity_spin());
			std::vector<bool> seen(c.count(0));
			std::vector<Vec> pos(c.count(0));
			for (Id k = 0; k < groups.size(); ++k)
			{
				auto& group = groups[k];
				if (group.size() < 2)
					continue;
				auto root = group.front();
				std::vector<Id> queue{root.vertex};
				seen[root.vertex] = true;
				for (Id i = 0; i < queue.size(); ++i)
				{
					auto v = queue[i];
					for (auto edge : c.cell(0, v).cofaces)
					{
						auto [a, b] = c.edge(edge.id);
						auto w = v == a ? b : a;
						if (seen[w])
							continue;
						pos[w] = pos[v] + r.edges[edge.id] * (v == a ? 1. : -1.);
						seen[w] = true;
						queue.push_back(w);
					}
				}
				auto& q = rotations[k];
				std::optional<Vec> axis;
				for (auto a : group)
				{
					auto x = rotated(q, pos[a.vertex]), y = a.position - root.position;
					if (axis)
					{
						x = x - *axis * linalg::dot(*axis, x);
						y = y - *axis * linalg::dot(*axis, y);
					}
					if (!(linalg::length(x) > 1e-12 && linalg::length(y) > 1e-12))
						continue;
					x = x * (1 / linalg::length(x));
					y = y * (1 / linalg::length(y));
					if (axis)
					{
						auto angle = std::atan2(linalg::dot(*axis, linalg::cross(x, y)), linalg::dot(x, y));
						q = q * Quaternion{std::cos(angle / 2), *axis * (-std::sin(angle / 2))};
						break;
					}
					q = align(x, y);
					axis = y;
				}
			}
			for (Id i = 0; i < r.oriented.size(); ++i)
				r.oriented[i] = r.oriented[i] * rotations[report.vertex_component[c.face(i)[0]]];
			for (Id i = 0; i < r.edges.size(); ++i)
				r.edges[i] = rotated(rotations[report.vertex_component[c.edge(i)[0]]], r.edges[i]);
		}
	} // namespace
	SpinResult<FrameProjection> project_frames(const Complex& c, const ShapeProblem& p, std::span<const Quaternion> q)
	{
		auto& m = p.metric;
		if (m.topology != c.revision())
			return spin_error(SpinError::stale);
		if (q.size() != c.count(2))
			return spin_error(SpinError::size);
		FrameProjection r;
		r.oriented.assign(q.begin(), q.end());
		r.mismatch.resize(c.count(1));
		for (Id e = 0; e < c.count(1); ++e)
		{
			auto& pair = c.cell(1, e).cofaces;
			auto edge = [&](topology::Incidence f)
			{
				auto z = tangent_quat(m.direction(c, f.id, e).value());
				return rotated(q[f.id], z.imaginary()) * (m.lengths[e] * f.sign);
			};
			auto a = edge(pair.front());
			if (pair.size() == 2)
			{
				auto b = edge(pair.back());
				r.mismatch[e] = linalg::length(a - b);
				a = (a + b) * .5;
			}
			r.edges.push_back(a);
		}
		orient(c, p, r);
		auto output = p.projection.project(c, r.edges);
		if (!output)
			return std::unexpected(output.error());
		r.output = std::move(*output);
		return r;
	}
	SpinResult<Spinors> correct_frames(const Complex& c, const Metric& m, const FrameProjection& r, double dt,
	                                   double penalty)
	{
		if (!(dt > 0) || !(penalty >= 0) || !std::isfinite(dt) || !std::isfinite(penalty))
			return spin_error(SpinError::invalid);
		if (r.oriented.size() != c.count(2))
			return spin_error(SpinError::size);
		auto fit = fit_frames(c, m, r.output.positions, r.oriented);
		if (!fit)
			return fit;
		for (Id i = 0; i < fit->size(); ++i)
		{
			double w = penalty == 0 ? 0 : std::exp(-dt / (penalty * m.faces[i].area));
			(*fit)[i] = unit(r.oriented[i] * w + (*fit)[i] * (1 - w));
		}
		return fit;
	}
} // namespace almond::math::discrete
