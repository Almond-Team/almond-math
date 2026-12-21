#include "almond/math/discrete/spin_edges.hpp"
namespace almond::math::discrete
{
	EdgeIntegral integrate_edge(Vec edge, Quaternion a, Quaternion b)
	{
		auto v = pure(edge), u = linalg::conjugate(a) * v, w = linalg::conjugate(b) * v, d = b - a;
		auto square = inner(d, d);
		auto t = square > 0 ? std::clamp(-inner(a, d) / square, 0., 1.) : 0.;
		return {((u * a + w * b) * (1. / 3) + (u * b + w * a) * (1. / 6)).imaginary(), length(a + d * t), t};
	}
	SpinResult<Differential> integrate_field(const Complex& c, Positions x, std::span<const Quaternion> q,
	                                         double tolerance)
	{
		if (x.size() != c.count(0) || q.size() != x.size())
			return spin_error(SpinError::size);
		if (c.dimension() != 2 || !(tolerance >= 0) || !std::isfinite(tolerance))
			return spin_error(SpinError::invalid);
		Differential r;
		double scale = 0;
		for (Id i = 0; i < q.size(); ++i)
		{
			auto norm = length(q[i]);
			if (!std::isfinite(norm) || !std::isfinite(linalg::length(x[i])))
				return spin_error(SpinError::non_finite, 0, i);
			scale = std::max(scale, norm);
		}
		double eps = tolerance * scale;
		for (Id i = 0; i < q.size(); ++i)
			if (length(q[i]) <= eps)
				r.singular_vertices.push_back(i);
		for (Id e = 0; e < c.count(1); ++e)
		{
			auto [i, j] = c.edge(e);
			auto v = integrate_edge(x[j] - x[i], q[i], q[j]);
			if (!std::isfinite(linalg::length(v.value)))
				return spin_error(SpinError::non_finite, 1, e);
			r.edges.push_back(v.value);
			if (v.minimum <= eps)
				r.singular_edges.push_back(e);
		}
		for (Id f = 0; f < c.count(2); ++f)
		{
			auto [i, j, k] = c.face(f);
			auto o = q[i], a = q[j] - o, b = q[k] - o;
			double aa = inner(a, a), ab = inner(a, b);
			if (aa == 0)
				continue;
			auto h = b - a * (ab / aa);
			double hh = inner(h, h);
			if (hh == 0)
				continue;
			auto v = -inner(o, h) / hh, u = -(inner(o, a) + v * ab) / aa;
			if (u > tolerance && v > tolerance && u + v < 1 - tolerance && length(o + a * u + b * v) <= eps)
				r.singular_faces.push_back(f);
		}
		return r;
	}
	SpinResult<Distortion> distortion(const Complex& c, const Metric& m, Positions x)
	{
		Distortion result;
		double area = 0;
		for (auto& v : x)
			if (!std::isfinite(linalg::length(v)))
				return spin_error(SpinError::non_finite);
		for (Id i = 0; i < c.count(2); ++i)
		{
			auto fit = fit_face(c, m, i, x);
			if (!fit)
			{
				if (fit.error().reason != SpinError::rank)
					return std::unexpected(fit.error());
				result.collapsed.push_back(i);
				auto f = c.face(i);
				Vec u, v;
				for (Id j = 1; j < 3; ++j)
				{
					auto d = x[f[j]] - x[f[0]];
					auto g = m.faces[i].gradients[j];
					u += d * g.real;
					v += d * g.imaginary;
				}
				result.faces.push_back(
					{std::hypot(linalg::length(u), linalg::length(v)), 0, std::numeric_limits<double>::infinity()});
				result.mean_error = std::numeric_limits<double>::infinity();
				continue;
			}
			double ratio = fit->largest / fit->smallest;
			result.faces.push_back({fit->largest, fit->smallest, ratio});
			result.mean_error += m.faces[i].area * (ratio - 1);
			area += m.faces[i].area;
		}
		if (area > 0)
			result.mean_error /= area;
		return result;
	}
} // namespace almond::math::discrete
