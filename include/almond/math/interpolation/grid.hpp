#pragma once
#include <array>
#include <limits>
#include <optional>

#include "almond/math/interpolation/nodes.hpp"
#include "almond/math/storage/tensor_view.hpp"

namespace almond::math::interpolation
{
	enum class Kernel
	{
		linear,
		cubic,
		bspline
	};
	template <detail::SupportedCoefficient T>
	struct Axis
	{
		std::span<const T> knots;
		Kernel kernel{Kernel::linear};
		Boundary boundary{Boundary::reject};
		Side side{Side::unique};
	};
	namespace grid
	{
		template <typename T>
		struct Support
		{
			std::size_t count{};
			Index<4> indices{};
			std::array<T, 4> weights{}, derivatives{};
		};

		template <class T>
		auto spline_support(Axis<T> axis, T u) -> Result<Support<T>>
		{
			// A cubic B-spline axis supplies its entire knot vector. The samples are controls.
			auto x = axis.knots;
			if (x.size() < 8)
				return std::unexpected(NumericError::invalid_argument);
			auto n = x.size() - 4;
			for (std::size_t i = 0; i < x.size(); ++i)
				if (!std::isfinite(x[i]) || (i && x[i] < x[i - 1]) || (i >= 4 && x[i] == x[i - 4]))
					return std::unexpected(NumericError::degenerate);
			const std::array<T, 2> range{x[3], x[n]};
			if (auto valid = validate_axis<T>(range); !valid)
				return std::unexpected(valid.error());
			auto location = nodal::locate<T>(range, u, axis.boundary, axis.side);
			if (!location)
				return std::unexpected(location.error());
			if (u < range[0] || u > range[1])
				u = x[3] + location->t * location->extent;
			const T key = std::clamp(u, x[3], x[n]);
			const bool left = key == x[n] || (axis.side == Side::left && key > x[3]);
			const auto it =
				left ? std::lower_bound(x.begin(), x.end(), key) : std::upper_bound(x.begin(), x.end(), key);
			const auto span = std::size_t(it - x.begin()) - 1;
			Support<T> s;
			s.count = 4;
			for (std::size_t col = 0; col < 4; ++col)
			{
				s.indices[col] = span - 3 + col;
				std::array<T, 4> a{}, d{};
				a[col] = 1;
				for (unsigned r = 1; r <= 3; ++r)
					for (unsigned j = 3; j >= r; --j)
					{
						const auto k = span - 3 + j;
						const auto h = x[k + 4 - r] - x[k], t = (u - x[k]) / h;
						d[j] = std::lerp(d[j - 1], d[j], t) + (a[j] - a[j - 1]) / h;
						a[j] = std::lerp(a[j - 1], a[j], t);
					}
				s.weights[col] = a[3];
				s.derivatives[col] = d[3] * location->orientation;
			}
			return s;
		}
		template <class T>
		auto support(Axis<T> axis, T u) -> Result<Support<T>>
		{
			if (axis.kernel == Kernel::bspline)
				return spline_support(axis, u);
			auto x = axis.knots;
			if (auto valid = validate_axis(x); !valid)
				return std::unexpected(valid.error());
			auto location = nodal::locate(x, u, axis.boundary, axis.side);
			if (!location)
				return std::unexpected(location.error());
			auto [i, t, h, orientation] = *location;
			const auto n = x.size();
			Support<T> result;
			if (axis.kernel == Kernel::linear)
			{
				result.count = 2;
				result.indices = {i, i + 1};
				result.weights = {1 - t, t};
				result.derivatives = {-orientation / h, orientation / h};
				return result;
			}
			result.count = 4;
			result.indices = {i ? i - 1 : i, i, i + 1, std::min(i + 2, n - 1)};
			// Tangents are measured per unit of the central segment, including unequal spacings.
			T a = i ? x[i] - x[i - 1] : h, b = i + 2 < n ? x[i + 2] - x[i + 1] : h;
			bool extend_left = !i, extend_right = i + 2 == n;
			if (axis.boundary == Boundary::clamp_indices)
			{
				extend_left = extend_right = false;
				if (u < x.front() || (u == x.front() && axis.side == Side::left))
				{
					result.indices = {0, 0, 0, 1};
					t = std::max(T{}, 1 + (u - x.front()) / h);
					orientation = 1;
					a = b = h;
				}
				else if (u > x.back() || (u == x.back() && axis.side == Side::right))
				{
					result.indices = {n - 2, n - 1, n - 1, n - 1};
					t = std::min(T{1}, (u - x.back()) / h);
					orientation = 1;
					a = b = h;
				}
			}
			auto combine = [&](T v0, T v1, T m0, T m1)
			{
				const T left = extend_left ? T{} : h / (a + h) * (h / a);
				const T right = extend_right ? T{} : h / (h + b) * (h / b);
				const T center = (extend_left ? 1 : a / (a + h)) * m0 + (extend_right ? 1 : b / (h + b)) * m1;
				return std::array<T, 4>{-left * m0, v0 + left * m0 - center, v1 + center - right * m1, right * m1};
			};
			const T t2 = t * t, q = t2 * (3 - 2 * t);
			result.weights = combine(1 - q, q, t * (1 - t) * (1 - t), t2 * (t - 1));
			result.derivatives = combine(6 * t * (t - 1), 6 * t * (1 - t), 1 - 4 * t + 3 * t2, 3 * t2 - 2 * t);
			for (auto& d : result.derivatives)
				d *= orientation / h;
			return result;
		}
	} // namespace grid

	template <typename T, std::size_t N>
	struct GridSample
	{
		T value{};
		std::array<T, N> gradient{};
	};
	template <detail::SupportedCoefficient T, std::size_t N>
	requires(N > 0)
	class GridWeights
	{
		using Support = grid::Support<T>;
		std::array<Support, N> axes_{};
		std::array<std::optional<Support>, N> alternate_{};
		Index<N> shape_{};
		std::size_t count_{1};
		GridWeights() = default;

	public:
		[[nodiscard]] static auto prepare(const std::array<Axis<T>, N>& axes, const std::array<T, N>& point)
			-> Result<GridWeights>
		{
			GridWeights result;
			std::size_t full = 1;
			for (std::size_t k = 0; k < N; ++k)
			{
				auto w = grid::support(axes[k], point[k]);
				if (!w)
					return std::unexpected(w.error());
				const auto n = axes[k].knots.size() - (axes[k].kernel == Kernel::bspline ? 4 : 0);
				if (full > std::numeric_limits<std::size_t>::max() / n ||
				    result.count_ > std::numeric_limits<std::size_t>::max() / w->count)
					return std::unexpected(NumericError::out_of_range);
				full *= n;
				result.count_ *= w->count;
				result.axes_[k] = *w;
				result.shape_[k] = n;
				if (axes[k].side == Side::unique)
				{
					auto other = axes[k];
					other.side = Side::left;
					auto left = grid::support(other, point[k]);
					other.side = Side::right;
					auto right = grid::support(other, point[k]);
					if (left && right &&
					    (left->indices != right->indices || left->derivatives != right->derivatives ||
					     left->weights != right->weights))
					{
						result.axes_[k] = *right;
						result.alternate_[k] = *left;
					}
				}
			}
			return result;
		}
		[[nodiscard]] auto support_size() const noexcept
		{
			return count_;
		}
		template <typename V>
		requires std::same_as<std::remove_const_t<V>, T>
		[[nodiscard]] auto apply(TensorView<V, N> view) const -> Result<GridSample<T, N>>
		{
			auto result = contract(view);
			if (!result)
				return result;
			for (std::size_t k = 0; k < N; ++k)
			{
				if (!alternate_[k])
					continue;
				auto other = *this;
				other.axes_[k] = *alternate_[k];
				const auto lhs = other.contract(view);
				if (!lhs)
					return std::unexpected(lhs.error());
				const auto differs = [](T a, T b)
				{
					return std::abs(a - b) >
					       T{64} * std::numeric_limits<T>::epsilon() * std::max({T{1}, std::abs(a), std::abs(b)});
				};
				if (differs(lhs->value, result->value) || differs(lhs->gradient[k], result->gradient[k]))
					return std::unexpected(NumericError::degenerate);
			}
			return result;
		}

	private:
		template <class V>
		auto contract(TensorView<V, N> view) const -> Result<GridSample<T, N>>
		{
			if (view.extents() != shape_)
				return std::unexpected(NumericError::invalid_argument);
			GridSample<T, N> out;
			for (std::size_t sample = 0; sample < count_; ++sample)
			{
				Index<N> index{}, key{};
				std::array<T, N + 1> prefix{};
				prefix[0] = 1;
				auto remaining = sample;
				for (std::size_t k = 0; k < N; ++k)
				{
					const auto& a = axes_[k];
					const auto i = remaining % a.count;
					remaining /= a.count;
					key[k] = i;
					index[k] = a.indices[i];
					prefix[k + 1] = prefix[k] * a.weights[i];
				}
				const T value = view.at(index);
				if (!std::isfinite(value))
					return std::unexpected(NumericError::non_finite);
				out.value += value * prefix[N];
				T suffix = value;
				for (std::size_t k = N; k > 0; --k)
				{
					const auto& a = axes_[k - 1];
					const auto i = key[k - 1];
					out.gradient[k - 1] += prefix[k - 1] * a.derivatives[i] * suffix;
					suffix *= a.weights[i];
				}
			}
			if (!std::isfinite(out.value))
				return std::unexpected(NumericError::out_of_range);
			for (T d : out.gradient)
				if (!std::isfinite(d))
					return std::unexpected(NumericError::out_of_range);
			return out;
		}
	};
} // namespace almond::math::interpolation
