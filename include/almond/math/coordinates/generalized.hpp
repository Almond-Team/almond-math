#pragma once
#include <map>
#include <numbers>
#include <set>
#include <span>
#include <vector>

#include "almond/math/geometry/simplex.hpp"
#include "almond/math/geometry/triangle_query.hpp"

namespace almond::math::coordinates
{
	enum class PolygonMethod
	{
		wachspress,
		mean_value,
		discrete_harmonic
	};
	template <class T>
	struct ControlWeights
	{
		std::vector<std::size_t> ids;
		std::vector<T> values;
		template <class Get>
		auto interpolate(const Get& fetch) const
		{
			auto s = fetch(ids.front()) * values.front();
			for (std::size_t i = 1; i < ids.size(); ++i)
				s = s + fetch(ids[i]) * values[i];
			return s;
		}
	};
	namespace weights
	{
		template <class T>
		auto prepare(std::size_t n, std::span<const std::size_t> ids)
		{
			ControlWeights<T> result;
			if (ids.empty())
				for (std::size_t i = 0; i < n; ++i)
					result.ids.push_back(i);
			else if (ids.size() == n && std::set<std::size_t>(ids.begin(), ids.end()).size() == n)
				result.ids.assign(ids.begin(), ids.end());
			result.values.resize(result.ids.size());
			return result;
		}
		template <class T>
		auto normalize(ControlWeights<T> w) -> std::expected<ControlWeights<T>, NumericError>
		{
			T sum{}, norm{};
			for (T v : w.values)
			{
				sum += v;
				norm += std::abs(v);
			}
			if (!std::isfinite(norm) || std::abs(sum) <= 64 * std::numeric_limits<T>::epsilon() * norm)
				return std::unexpected(NumericError::ill_conditioned);
			for (auto& x : w.values)
				x /= sum;
			return w;
		}
	} // namespace weights
	/// Interior or boundary of a simple polygon. IDs refer to controls, indices to cyclic storage.
	template <class T = double, class Frame = void>
	auto polygon_weights(std::span<const linalg::Vec2<T, Frame>> points, const linalg::Vec2<T, Frame>& x,
	                     PolygonMethod method = PolygonMethod::mean_value, std::span<const std::size_t> ids = {})
		-> std::expected<ControlWeights<T>, NumericError>
	{
		using V = linalg::Vec2<T, Frame>;
		const auto n = points.size();
		auto result = weights::prepare<T>(n, ids);
		if (n < 3 || result.ids.empty())
			return std::unexpected(NumericError::invalid_argument);
		auto& w = result.values;
		if (!detail::finite(x))
			return std::unexpected(NumericError::non_finite);
		for (auto& v : points)
			if (!detail::finite(v))
				return std::unexpected(NumericError::non_finite);
		auto cross = [](const V& a, const V& b)
		{
			return a[0] * b[1] - a[1] * b[0];
		};
		auto sign = [](auto& a, auto& b, auto& c)
		{
			return static_cast<int>(*geometry::orientation(a, b, c));
		};
		auto on = [](auto& a, auto& b, auto& p)
		{
			return linalg::dot(p - a, p - b) <= 0;
		};
		auto intersects = [&](auto& a, auto& b, auto& c, auto& d)
		{
			int s = sign(a, b, c), t = sign(a, b, d), u = sign(c, d, a), v = sign(c, d, b);
			return (s * t < 0 && u * v < 0) || (!s && on(a, b, c)) || (!t && on(a, b, d)) || (!u && on(c, d, a)) ||
			       (!v && on(c, d, b));
		};
		int turn = 0, winding = 0;
		bool boundary = false;
		for (std::size_t i = 0; i < n; ++i)
		{
			auto j = (i + 1) % n;
			auto& a = points[i];
			auto& b = points[j];
			auto& prev = points[(i + n - 1) % n];
			auto edge = b - a;
			auto len2 = linalg::dot(edge, edge);
			if (!(len2 > 0))
				return std::unexpected(NumericError::degenerate);
			int k = sign(prev, a, b);
			if (!k && linalg::dot(prev - a, edge) > 0)
				return std::unexpected(NumericError::degenerate);
			if (method != PolygonMethod::mean_value && (!k || k * turn < 0))
				return std::unexpected(NumericError::invalid_argument);
			turn = k;
			for (std::size_t l = i + 1; l < n; ++l)
				if (l != j && (l + 1) % n != i && intersects(a, b, points[l], points[(l + 1) % n]))
					return std::unexpected(NumericError::invalid_argument);
			int s = sign(a, b, x);
			if (!s && on(a, b, x))
			{
				auto t = linalg::dot(x - a, edge) / len2;
				w[i] = 1 - t;
				w[j] = t;
				boundary = true;
			}
			if (a[1] <= x[1] && b[1] > x[1] && s > 0)
				++winding;
			if (a[1] > x[1] && b[1] <= x[1] && s < 0)
				--winding;
		}
		if (boundary)
			return result;
		if (!winding)
			return std::unexpected(NumericError::out_of_range);
		for (std::size_t i = 0; i < n; ++i)
		{
			auto a = points[(i + n - 1) % n] - x, b = points[i] - x, c = points[(i + 1) % n] - x;
			auto left = cross(a, b), right = cross(b, c);
			if (method == PolygonMethod::mean_value)
			{
				auto half = [&](auto& u, auto& v)
				{
					auto d = linalg::dot(u, v), r = linalg::length(u) * linalg::length(v);
					return d >= 0 ? cross(u, v) / (r + d) : (r - d) / cross(u, v);
				};
				w[i] = (half(a, b) + half(b, c)) / linalg::length(b);
			}
			else if (method == PolygonMethod::wachspress)
				w[i] = cross(b - a, c - b) / left / right;
			else
				w[i] = linalg::dot(a, a - b) / left + linalg::dot(c, c - b) / right;
		}
		return weights::normalize(std::move(result));
	}
	using CageFace = std::array<std::size_t, 3>;
	template <class T = double, class Frame = void>
	auto mean_value_3d(std::span<const linalg::Vec3<T, Frame>> p, std::span<const CageFace> faces,
	                   const linalg::Vec3<T, Frame>& x, std::span<const std::size_t> ids = {})
		-> std::expected<ControlWeights<T>, NumericError>
	{
		using V = linalg::Vec3<T, Frame>;
		using S = geometry::Simplex<2, T, Frame>;
		using P = typename S::Position;
		auto w = weights::prepare<T>(p.size(), ids);
		if (w.ids.size() < 4 || faces.size() < 4)
			return std::unexpected(NumericError::invalid_argument);
		std::map<std::size_t, std::map<std::size_t, std::size_t>> links;
		for (auto f : faces)
			for (std::size_t i = 0; i < 3; ++i)
			{
				auto a = f[i], b = f[(i + 1) % 3], c = f[(i + 2) % 3];
				if (a >= p.size() || a == b || !links[a].emplace(b, c).second)
					return std::unexpected(NumericError::invalid_argument);
			}
		if (links.size() != p.size())
			return std::unexpected(NumericError::invalid_argument);
		for (auto& [vertex, link] : links)
		{
			auto start = link.begin()->first, j = start;
			std::size_t count{};
			do
			{
				if (!link.contains(j) || ++count > link.size())
					return std::unexpected(NumericError::invalid_argument);
				j = link.at(j);
			}
			while (j != start);
			if (count != link.size() || count < 3)
				return std::unexpected(NumericError::invalid_argument);
		}
		std::vector<std::size_t> stack{0};
		std::set<std::size_t> seen{0};
		while (!stack.empty())
		{
			auto a = stack.back();
			stack.pop_back();
			for (auto& entry : links.at(a))
				if (seen.insert(entry.first).second)
					stack.push_back(entry.first);
		}
		if (seen.size() != p.size())
			return std::unexpected(NumericError::invalid_argument);
		bool boundary = false;
		for (auto f : faces)
		{
			auto tri = S::make({P{p[f[0]]}, P{p[f[1]]}, P{p[f[2]]}});
			if (!tri || tri->rank() != 2)
				return std::unexpected(NumericError::degenerate);
			auto q = tri->project(P{x});
			if (!q)
				return std::unexpected(q.error());
			if (q->contained && !boundary)
			{
				for (std::size_t i = 0; i < 3; ++i)
					w.values[f[i]] = q->barycentric[i];
				boundary = true;
			}
		}
		if (boundary)
			return w;
		T solid{};
		for (auto f : faces)
		{
			std::array<V, 3> u, m;
			for (std::size_t i = 0; i < 3; ++i)
			{
				auto d = p[f[i]] - x;
				u[i] = d * (T(1) / linalg::length(d));
			}
			T det = linalg::dot(u[0], linalg::cross(u[1], u[2]));
			if (std::abs(det) <= 16 * std::numeric_limits<T>::epsilon())
				continue;
			T denom = 1;
			V moment;
			for (std::size_t i = 0; i < 3; ++i)
			{
				auto j = (i + 1) % 3;
				auto normal = linalg::cross(u[i], u[j]);
				auto len = linalg::length(normal), dot = linalg::dot(u[i], u[j]);
				denom += dot;
				m[i] = normal * (T(1) / len);
				moment += m[i] * std::atan2(len, dot);
			}
			solid += 2 * std::atan2(det, denom);
			for (std::size_t i = 0; i < 3; ++i)
			{
				auto& opposite = m[(i + 1) % 3];
				w.values[f[i]] += linalg::dot(moment, opposite) / linalg::dot(p[f[i]] - x, opposite);
			}
		}
		if (std::abs(solid) < 2 * std::numbers::pi_v<T>)
			return std::unexpected(NumericError::out_of_range);
		return weights::normalize(std::move(w));
	}
} // namespace almond::math::coordinates
