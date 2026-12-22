#pragma once
#include "almond/math/interpolation/nodes.hpp"
#include "almond/math/linalg/vector_ops.hpp"

namespace almond::math::interpolation
{
	template <detail::SupportedCoefficient T, std::size_t N, class Frame = void>
	class BSpline
	{
		using Weighted = std::array<T, N + 1>;
		struct Jet
		{
			Weighted value{}, first{}, second{};
		};
		std::vector<T> knots_;
		std::vector<Weighted> controls_;
		std::size_t degree_{};
		BSpline() = default;
		auto span(T u, Side side) const -> std::size_t
		{
			if (u == upper())
				side = Side::left;
			if (u == lower())
				side = Side::right;
			auto it = side == Side::left ? std::lower_bound(knots_.begin(), knots_.end(), u) :
			                               std::upper_bound(knots_.begin(), knots_.end(), u);
			return std::size_t(it - knots_.begin()) - 1;
		}
		auto valid(T u) const -> bool
		{
			return u >= lower() && u <= upper();
		}
		auto interior(T u) const -> bool
		{
			return u > lower() && u < upper();
		}
		auto multiplicity(T u) const -> std::size_t
		{
			const auto [a, b] = std::equal_range(knots_.begin(), knots_.end(), u);
			return std::size_t(b - a);
		}

	public:
		using Vector = linalg::Vec<T, N, Frame>;
		using Sample = std::array<Vector, 3>;
		/// The convex hull property requires positive rational weights.
		[[nodiscard]] auto control_bounds() const -> Result<std::array<Vector, 2>>
		{
			std::array<Vector, 2> box{};
			for (const auto& p : controls_)
			{
				if (!(p[N] > 0))
					return std::unexpected(NumericError::unavailable);
				for (std::size_t j = 0; j < N; ++j)
				{
					auto x = p[j] / p[N];
					if (!std::isfinite(x))
						return std::unexpected(NumericError::out_of_range);
					if (&p == &controls_.front())
						box[0][j] = box[1][j] = x;
					box[0][j] = std::min(box[0][j], x);
					box[1][j] = std::max(box[1][j], x);
				}
			}
			return box;
		}
		[[nodiscard]] auto lower() const noexcept -> T
		{
			return knots_[degree_];
		}
		[[nodiscard]] auto upper() const noexcept -> T
		{
			return knots_[controls_.size()];
		}

		[[nodiscard]] static auto make(std::size_t degree, std::span<const T> knots, std::span<const Vector> controls,
		                               std::span<const T> weights = {}) -> Result<BSpline>
		{
			if (degree >= controls.size() || knots.size() <= controls.size() ||
			    knots.size() - controls.size() - 1 != degree || (!weights.empty() && weights.size() != controls.size()))
				return std::unexpected(NumericError::invalid_argument);
			std::size_t run = 1;
			for (std::size_t i = 0; i < knots.size(); ++i)
			{
				if (!std::isfinite(knots[i]))
					return std::unexpected(NumericError::non_finite);
				if (i && knots[i] < knots[i - 1])
					return std::unexpected(NumericError::invalid_argument);
				run = i && knots[i] == knots[i - 1] ? run + 1 : 1;
				if (run > degree + 1)
					return std::unexpected(NumericError::degenerate);
			}
			if (!(knots[degree] < knots[controls.size()]) || !std::isfinite(knots.back() - knots.front()))
				return std::unexpected(NumericError::degenerate);
			BSpline out;
			out.degree_ = degree;
			out.knots_.assign(knots.begin(), knots.end());
			out.controls_.resize(controls.size());
			for (std::size_t i = 0; i < controls.size(); ++i)
			{
				const auto w = weights.empty() ? T{1} : weights[i];
				if (!std::isfinite(w))
					return std::unexpected(NumericError::non_finite);
				out.controls_[i][N] = w;
				for (std::size_t k = 0; k < N; ++k)
				{
					const auto v = controls[i][k] * w;
					if (!std::isfinite(v))
						return std::unexpected(NumericError::non_finite);
					out.controls_[i][k] = v;
				}
			}
			return out;
		}
		[[nodiscard]] static auto bezier(std::span<const Vector> controls, std::span<const T> weights = {})
			-> Result<BSpline>
		{
			if (controls.empty() || controls.size() > std::vector<T>{}.max_size() / 2)
				return std::unexpected(NumericError::invalid_argument);
			std::vector<T> knots(controls.size() * 2);
			std::fill(knots.begin() + controls.size(), knots.end(), T{1});
			return make(controls.size() - 1, knots, controls, weights);
		}

	private:
		auto de_boor(T u, Side side, unsigned order) const -> Result<Sample>
		{
			const auto k = span(u, side), p = degree_;
			std::vector<Jet> work(p + 1);
			for (std::size_t j = 0; j <= p; ++j)
				work[j].value = controls_[k - p + j];
			for (std::size_t r = 1; r <= p; ++r)
				for (auto j = p; j >= r; --j)
				{
					const auto i = k - p + j;
					const T h = knots_[i + p + 1 - r] - knots_[i];
					if (!(h > 0))
						return std::unexpected(NumericError::degenerate);
					const T t = (u - knots_[i]) / h;
					const auto& a = work[j - 1];
					auto& b = work[j];
					for (std::size_t axis = 0; axis <= N; ++axis)
					{
						if (order > 1)
							b.second[axis] =
								std::lerp(a.second[axis], b.second[axis], t) + 2 * (b.first[axis] - a.first[axis]) / h;
						if (order)
							b.first[axis] =
								std::lerp(a.first[axis], b.first[axis], t) + (b.value[axis] - a.value[axis]) / h;
						b.value[axis] = std::lerp(a.value[axis], b.value[axis], t);
					}
				}
			const auto& [v, d, dd] = work.back();
			if (v[N] == 0)
				return std::unexpected(NumericError::zero_weight);
			Sample result{};
			for (std::size_t i = 0; i < N; ++i)
			{
				result[0][i] = v[i] / v[N];
				if (order)
					result[1][i] = (d[i] - result[0][i] * d[N]) / v[N];
				if (order > 1)
					result[2][i] = (dd[i] - 2 * result[1][i] * d[N] - result[0][i] * dd[N]) / v[N];
				for (unsigned j = 0; j <= order; ++j)
					if (!std::isfinite(result[j][i]))
						return std::unexpected(NumericError::out_of_range);
			}
			return result;
		}

	public:
		[[nodiscard]] auto evaluate(T u, unsigned order = 0, Side side = Side::unique) const -> Result<Vector>
		{
			if (order > 2)
				return std::unexpected(NumericError::invalid_argument);
			if (!valid(u))
				return std::unexpected(NumericError::out_of_range);
			auto right = de_boor(u, side, order);
			if (!right)
				return std::unexpected(right.error());
			if (side == Side::unique && interior(u) && multiplicity(u) && multiplicity(u) + order > degree_)
			{
				auto left = de_boor(u, Side::left, order);
				if (!left)
					return std::unexpected(left.error());
				for (unsigned k = 0; k <= order; ++k)
					for (std::size_t j = 0; j < N; ++j)
					{
						const T a = (*left)[k][j], b = (*right)[k][j];
						if (std::abs(a - b) >
						    T{64} * std::numeric_limits<T>::epsilon() * std::max({T{1}, std::abs(a), std::abs(b)}))
							return std::unexpected(NumericError::degenerate);
					}
			}
			return (*right)[order];
		}
		[[nodiscard]] auto insert(T u) const -> Result<BSpline>
		{
			if (!interior(u))
				return std::unexpected(NumericError::out_of_range);
			const auto p = degree_, k = span(u, Side::right), s = multiplicity(u);
			if (s >= p)
				return std::unexpected(NumericError::degenerate);
			BSpline out = *this;
			out.knots_.insert(out.knots_.begin() + k + 1, u);
			out.controls_.insert(out.controls_.begin() + k - s, controls_[k - s]);
			for (std::size_t i = k - p + 1; i <= k - s; ++i)
			{
				const T t = (u - knots_[i]) / (knots_[i + p] - knots_[i]);
				for (std::size_t j = 0; j <= N; ++j)
					out.controls_[i][j] = std::lerp(controls_[i - 1][j], controls_[i][j], t);
			}
			return out;
		}
		[[nodiscard]] auto split(T u) const -> Result<std::pair<BSpline, BSpline>>
		{
			if (!interior(u))
				return std::unexpected(NumericError::out_of_range);
			auto curve = *this;
			for (auto s = multiplicity(u); s < degree_; ++s)
			{
				auto next = curve.insert(u);
				if (!next)
					return std::unexpected(next.error());
				curve = std::move(*next);
			}
			const auto k = curve.span(u, Side::right), joint = k - degree_;
			const bool disjoint = curve.multiplicity(u) > degree_;
			BSpline left, right;
			left.degree_ = right.degree_ = degree_;
			left.controls_.assign(curve.controls_.begin(), curve.controls_.begin() + joint + std::size_t(!disjoint));
			right.controls_.assign(curve.controls_.begin() + joint, curve.controls_.end());
			left.knots_.assign(curve.knots_.begin(), curve.knots_.begin() + k + 1);
			if (!disjoint)
				left.knots_.push_back(u);
			right.knots_.assign(curve.knots_.begin() + joint, curve.knots_.end());
			right.knots_.front() = u;
			return std::pair{std::move(left), std::move(right)};
		}
	};
} // namespace almond::math::interpolation
