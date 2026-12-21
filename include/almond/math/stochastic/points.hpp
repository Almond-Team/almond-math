#pragma once
#include <vector>

#include "almond/math/linalg/vector.hpp"
#include "almond/math/probability/count_law.hpp"
namespace almond::math::stochastic
{
	using Point = linalg::Vec2<double>;
	using Points = std::vector<Point>;
	enum class Edge
	{
		open,
		periodic
	};
	struct Box
	{
		double width, height;
		Edge edge;
		bool valid() const noexcept
		{
			return width > 0 && height > 0 && std::isfinite(width * height) && width * height > 0 &&
			       edge <= Edge::periodic;
		}
		bool contains(Point p) const
		{
			return p[0] >= 0 && p[1] >= 0 && p[0] < width && p[1] < height;
		}
		auto distance(Point a, Point b) const -> double
		{
			auto x = std::abs(a[0] - b[0]), y = std::abs(a[1] - b[1]);
			if (edge == Edge::periodic)
			{
				x = std::min(x, width - x);
				y = std::min(y, height - y);
			}
			return std::hypot(x, y);
		}
	};
	inline auto fixed_count(Box box, unsigned count, sampling::Stream key) -> std::expected<Points, NumericError>
	{
		if (!box.valid())
			return std::unexpected(NumericError::invalid_argument);
		Points result;
		result.reserve(count);
		for (unsigned i = 0; i < count; i++)
		{
			auto block = sampling::philox_block(key, {i, 1, 0, 0});
			auto coordinate = [](double length, unsigned word)
			{
				return std::min(length * sampling::unit_interval(word), std::nextafter(length, 0.));
			};
			result.push_back(linalg::make_vec(coordinate(box.width, block[0]), coordinate(box.height, block[1])));
		}
		return result;
	}
	inline auto poisson(Box box, double intensity, sampling::Stream key, unsigned limit = UINT32_MAX)
		-> std::expected<Points, NumericError>
	{
		if (!box.valid() || !std::isfinite(intensity) || intensity < 0)
			return std::unexpected(NumericError::invalid_argument);
		if (intensity == 0)
			return Points{};
		auto law = probability::CountLaw::poisson({1, 1}, intensity * (box.width * box.height));
		if (!law)
			return std::unexpected(law.error());
		auto count = law->sample(key, {0, 0, 0, 0});
		if (!count)
			return std::unexpected(count.error());
		if (count->value > limit)
			return std::unexpected(NumericError::out_of_range);
		return fixed_count(box, static_cast<unsigned>(count->value), key);
	}
	inline auto window_count(std::span<const Point> points, Point lower, Point upper)
		-> std::expected<std::size_t, NumericError>
	{
		for (unsigned k = 0; k < 2; k++)
			if (!std::isfinite(lower[k]) || !std::isfinite(upper[k]) || !(lower[k] < upper[k]))
				return std::unexpected(NumericError::invalid_argument);
		std::size_t count = 0;
		for (auto& p : points)
		{
			if (!std::isfinite(p[0]) || !std::isfinite(p[1]))
				return std::unexpected(NumericError::non_finite);
			count += p[0] >= lower[0] && p[0] < upper[0] && p[1] >= lower[1] && p[1] < upper[1];
		}
		return count;
	}
	struct Disk
	{
		Points points;
		std::size_t attempts{}, comparisons{}, bytes{};
		bool exhausted{};
	};
	/// Cell sides are at least the radius, except for a single-cell dimension.
	/// Candidate order and the exclusion test are identical to the quadratic path.
	inline auto disk(Box box, std::span<const Point> candidates, double radius, std::size_t target, std::size_t budget)
		-> std::expected<Disk, NumericError>
	{
		if (!box.valid() || !(radius > 0 && std::isfinite(radius)))
			return std::unexpected(NumericError::invalid_argument);
		Disk out;
		auto cap = std::min({target, budget, candidates.size()});
		if (!cap)
			return Disk{{}, 0, 0, 0, target != 0};
		auto cells = [&](double length)
		{
			return std::max(1, int(std::min(std::floor(length / radius), std::ceil(std::sqrt(double(cap))))));
		};
		int w = cells(box.width), h = cells(box.height);
		std::vector<std::size_t> head(std::size_t(w) * std::size_t(h), SIZE_MAX), next(cap);
		out.points.reserve(cap);
		out.bytes = (head.capacity() + next.capacity()) * sizeof(std::size_t) + out.points.capacity() * sizeof(Point);
		auto key = [&](int i, int j)
		{
			return std::size_t(i) + std::size_t(w) * std::size_t(j);
		};
		for (auto p : candidates)
		{
			if (out.points.size() == target || out.attempts == budget)
				break;
			++out.attempts;
			if (!box.contains(p))
				return std::unexpected(NumericError::out_of_range);
			auto x = std::min(w - 1, int(p[0] / box.width * w)), y = std::min(h - 1, int(p[1] / box.height * h));
			bool accept = true;
			for (int j = y - 1; j <= y + 1 && accept; j++)
				for (int i = x - 1; i <= x + 1 && accept; i++)
				{
					if (box.edge == Edge::open && (j < 0 || i < 0 || i >= w || j >= h))
						continue;
					for (auto a = head[key((i + w) % w, (j + h) % h)]; a != SIZE_MAX; a = next[a])
					{
						++out.comparisons;
						if (box.distance(p, out.points[a]) < radius)
						{
							accept = false;
							break;
						}
					}
				}
			if (accept)
			{
				auto& first = head[key(x, y)];
				next[out.points.size()] = first;
				first = out.points.size();
				out.points.push_back(p);
			}
		}
		out.exhausted = out.points.size() != target;
		return out;
	}
	/// For nonplanar metrics the caller supplies the actual surface distance.
	/// No Euclidean pruning is applied to an arbitrary metric.
	template <class T, class Metric>
	auto exclude(std::span<const T> candidates, Metric distance, double radius, std::size_t target, std::size_t budget)
		-> std::expected<std::vector<std::size_t>, NumericError>
	{
		if (!(radius > 0 && std::isfinite(radius)))
			return std::unexpected(NumericError::invalid_argument);
		std::vector<std::size_t> kept;
		for (std::size_t i = 0; i < std::min(budget, candidates.size()) && kept.size() < target; i++)
		{
			bool accept = true;
			for (auto j : kept)
			{
				double d = distance(candidates[i], candidates[j]);
				if (!std::isfinite(d) || d < 0)
					return std::unexpected(NumericError::invalid_argument);
				if (d < radius)
				{
					accept = false;
					break;
				}
			}
			if (accept)
				kept.push_back(i);
		}
		return kept;
	}
	struct Pairs
	{
		std::vector<double> nearest;
		std::size_t pairs{};
		double ripley_k{};
	};
	inline auto pairs(Box box, std::span<const Point> x, double r) -> std::expected<Pairs, NumericError>
	{
		if (!box.valid() || x.size() < 2 || !(r > 0 && r <= std::min(box.width, box.height) / 2))
			return std::unexpected(NumericError::invalid_argument);
		Pairs result;
		result.nearest.assign(x.size(), INFINITY);
		for (std::size_t i = 0; i < x.size(); i++)
		{
			if (!box.contains(x[i]))
				return std::unexpected(NumericError::out_of_range);
			for (std::size_t j = 0; j < i; j++)
			{
				auto d = box.distance(x[i], x[j]);
				for (auto k : {i, j})
					result.nearest[k] = std::min(result.nearest[k], d);
				if (d <= r)
				{
					++result.pairs;
					const auto overlap =
						(1 - std::abs(x[i][0] - x[j][0]) / box.width) * (1 - std::abs(x[i][1] - x[j][1]) / box.height);
					result.ripley_k += box.edge == Edge::open ? 1 / overlap : 1;
				}
			}
		}
		result.ripley_k *= 2 * box.width * box.height / (double(x.size()) * double(x.size() - 1));
		return result;
	}
} // namespace almond::math::stochastic
