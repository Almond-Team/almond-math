#pragma once
#include "almond/math/interpolation/nodes.hpp"
#include "almond/math/polynomial/evaluate.hpp"

namespace almond::math::interpolation
{
	template <detail::SupportedCoefficient T>
	class PiecewiseCubic
	{
		using Cubic = polynomial::Polynomial<T, 3>;
		Samples<T> data_;
		std::vector<Cubic> pieces_;
		explicit PiecewiseCubic(Samples<T> data) : data_(std::move(data)) {}

	public:
		[[nodiscard]] static auto hermite(Samples<T> data, std::span<const T> slopes) -> Result<PiecewiseCubic>
		{
			PiecewiseCubic r{std::move(data)};
			auto x = r.data_.knots(), y = r.data_.values();
			if (x.size() != slopes.size())
				return std::unexpected(NumericError::invalid_argument);
			r.pieces_.reserve(x.size() - 1);
			for (std::size_t i = 1; i < x.size(); ++i)
			{
				const auto h = x[i] - x[i - 1], d = y[i] - y[i - 1], a = h * slopes[i - 1], b = h * slopes[i];
				Cubic c{{y[i - 1], a, 3 * d - 2 * a - b, a + b - 2 * d}};
				for (std::size_t k = 0; k < 4; ++k)
					if (!std::isfinite(c[k]))
						return std::unexpected(NumericError::non_finite);
				r.pieces_.push_back(c);
			}
			return r;
		}
		[[nodiscard]] static auto pchip(Samples<T> data) -> Result<PiecewiseCubic>
		{
			auto x = data.knots(), y = data.values();
			const auto n = x.size();
			std::vector<T> slope(n), h(n - 1), delta(n - 1);
			for (std::size_t i = 0; i < n - 1; ++i)
			{
				h[i] = x[i + 1] - x[i];
				delta[i] = (y[i + 1] - y[i]) / h[i];
				if (!std::isfinite(delta[i]))
					return std::unexpected(NumericError::out_of_range);
			}
			const auto endpoint = [](T d, T next, T a, T b) -> T
			{
				const auto s = d + a / (a + b) * (d - next);
				if (!d || std::signbit(s) != std::signbit(d))
					return 0;
				if (std::signbit(d) != std::signbit(next) && std::abs(s) > 3 * std::abs(d))
					return 3 * d;
				return s;
			};
			if (n == 2)
				slope[0] = slope[1] = delta[0];
			else
			{
				slope.front() = endpoint(delta[0], delta[1], h[0], h[1]);
				slope.back() = endpoint(delta.back(), delta[n - 3], h.back(), h[n - 3]);
				for (std::size_t i = 1; i < n - 1; ++i)
				{
					if (!delta[i - 1] || !delta[i] || std::signbit(delta[i - 1]) != std::signbit(delta[i]))
						continue;
					T w = (1 + h[i] / (h[i - 1] + h[i])) / 3;
					const auto scale = std::min(std::abs(delta[i - 1]), std::abs(delta[i]));
					slope[i] = scale / (w * (scale / delta[i - 1]) + (1 - w) * (scale / delta[i]));
				}
			}
			return hermite(std::move(data), slope);
		}
		[[nodiscard]] auto evaluate(T u, unsigned order = 0, Side side = Side::unique,
		                            Boundary boundary = Boundary::reject) const -> Result<T>
		{
			auto s = data_.locate(u, boundary, side);
			if (!s)
				return std::unexpected(s.error());
			if (!order && (s->t == 0 || s->t == 1))
				return data_.values()[s->index + std::size_t(s->t == 1)];
			if (order > 3)
				return T{};
			auto value = [&](Segment<T> part)
			{
				T v = polynomial::derivatives<3>(pieces_[part.index], part.t)[order];
				for (unsigned i = 0; i < order; ++i)
					v *= part.orientation / part.extent;
				return v;
			};
			T result = value(*s);
			if (order && side == Side::unique && (s->t == 0 || s->t == 1))
			{
				auto l = data_.locate(u, boundary, Side::left), r = data_.locate(u, boundary, Side::right);
				if (l && r &&
				    std::abs(value(*l) - value(*r)) >
				        T{64} * std::numeric_limits<T>::epsilon() * std::max(T{1}, std::abs(result)))
					return std::unexpected(NumericError::degenerate);
			}
			if (!std::isfinite(result))
				return std::unexpected(NumericError::out_of_range);
			return result;
		}
		[[nodiscard]] auto integral(T a, T b) const -> Result<T>
		{
			const bool reverse = a > b;
			auto lo = data_.locate(std::min(a, b)), hi = data_.locate(std::max(a, b));
			if (!std::isfinite(a) || !std::isfinite(b))
				return std::unexpected(NumericError::non_finite);
			if (!lo || !hi)
				return std::unexpected(NumericError::out_of_range);
			auto x = data_.knots();
			T total{};
			for (auto i = lo->index; i <= hi->index; ++i)
			{
				const auto& p = pieces_[i];
				auto area = [&](T t)
				{
					return t * (p[0] + t * (p[1] / 2 + t * (p[2] / 3 + t * p[3] / 4)));
				};
				total += (x[i + 1] - x[i]) * (area(i == hi->index ? hi->t : 1) - area(i == lo->index ? lo->t : 0));
			}
			if (!std::isfinite(total))
				return std::unexpected(NumericError::out_of_range);
			return reverse ? -total : total;
		}
	};
} // namespace almond::math::interpolation
