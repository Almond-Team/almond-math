#pragma once
#include "almond/math/lie/jacobian.hpp"
namespace almond::math::lie
{
	template <typename F>
	concept SmallFamily = F::spin || (F::affine && F::n <= 3) || std::same_as<F, Rotation<2>> ||
	                      std::same_as<F, Rotation<3>> || std::same_as<F, Rotation<4>>;
	namespace series
	{
		/// Explicit block generators in (omega,v,sigma) order. SE3 has [v]x below the diagonal.
		template <SmallFamily F, typename T, typename A>
		auto small_ad(const Tangent<F, T, A>& x) noexcept
		{
			using V = Coordinates<F, A>;
			linalg::LinearMap<V, V, T> m;
			constexpr auto n = F::n;
			constexpr auto d = n * (n - 1) / 2;
			auto skew = [&](std::size_t row, std::size_t col, std::size_t start, T scale)
			{
				for (std::size_t i = 0; i < 3; ++i)
				{
					auto j = (i + 1) % 3, k = (i + 2) % 3;
					m(row + k, col + j) = scale * x[start + i];
					m(row + j, col + k) = -scale * x[start + i];
				}
			};
			if constexpr (n == 3)
				skew(0, 0, 0, 1);
			if constexpr (F::affine)
			{
				const auto generator = hat(x);
				for (std::size_t i = 0; i < n; ++i)
				{
					for (std::size_t j = 0; j < n; ++j)
						m(d + i, d + j) = generator(i, j);
					if constexpr (std::same_as<F, Similarity<n>>)
						m(d + i, x.size - 1) = -x[d + i];
				}
				if constexpr (n == 3)
					skew(d, 0, d, 1);
				if constexpr (n == 2)
				{
					m(1, 0) = x[2];
					m(2, 0) = -x[1];
				}
			}
			if constexpr (n == 4 && F::spin)
			{
				skew(0, 0, 0, 2);
				skew(3, 3, 3, 2);
			}
			if constexpr (n == 4 && !F::spin)
			{
				const auto a = hat(x);
				for (std::size_t j = 0; j < d; ++j)
				{
					const auto b = hat(*Tangent<F, T, A>::basis(j));
					auto c = linalg::compose(a, b) - linalg::compose(b, a);
					linalg::set_column(m, j,
					                   algebra_detail::inverse_gram(algebra_detail::collect<F, T, A, false>(c)).data);
				}
			}
			return m;
		}
	} // namespace series
	template <SmallFamily F, typename T, typename A = void>
	class SmallJacobian
	{
	public:
		using X = Tangent<F, T, A>;
		using Y = Cotangent<F, T, A>;
		using V = Coordinates<F, A>;
		using M = linalg::LinearMap<V, V, T>;
		[[nodiscard]] static auto make(const X& x, Side side) noexcept -> std::expected<SmallJacobian, NumericError>
		{
			if (!detail::finite(x.data))
				return std::unexpected(NumericError::non_finite);
			auto a = series::small_ad(side == Side::left ? x : -x);
			const auto id = linalg::identity<V, T>();
			const auto norm = series::norm_one(a);
			if (!std::isfinite(norm))
				return std::unexpected(NumericError::out_of_range);
			if constexpr ((std::same_as<F, Rotation<3>> || std::same_as<F, Cover<3>>))
			{
				const auto angle = linalg::length(x.data);
				if (angle > T{0.25})
				{
					auto axis = a / angle;
					const T sine = std::sin(angle / 2);
					return SmallJacobian{id + axis * (2 * sine * sine / angle) +
					                     linalg::compose(axis, axis) * (1 - std::sin(angle) / angle)};
				}
			}
			int scale{};
			while (series::norm_one(a) > T{0.5})
			{
				a = a * T{0.5};
				++scale;
			}
			auto result = id, term = id;
			for (unsigned i = 1; i <= 32; ++i)
			{
				term = linalg::compose(a, term) / static_cast<T>(i + 1);
				result += term;
				if (series::norm_one(term) < std::numeric_limits<T>::epsilon())
					break;
			}
			// phi1(2A) = (I + exp(A)) phi1(A) / 2, exp(A) = I + A phi1(A).
			for (int i = 0; i < scale; ++i)
			{
				result = linalg::compose(id + linalg::compose(a, result) * T{0.5}, result);
				a = a * T{2};
				if (!detail::finite(result))
					return std::unexpected(NumericError::out_of_range);
			}
			return SmallJacobian{result};
		}
		[[nodiscard]] auto matrix() const noexcept -> const M&
		{
			return m_;
		}
		[[nodiscard]] auto apply(const X& x) const noexcept -> X
		{
			return {linalg::apply(m_, x.data)};
		}
		[[nodiscard]] auto transpose(const Y& y) const noexcept -> Y
		{
			return {linalg::apply(linalg::dual_map(m_), y.data)};
		}
		[[nodiscard]] auto solve(const X& v) const noexcept -> std::expected<X, NumericError>
		{
			if constexpr (std::same_as<F, Motion<3>>)
			{
				linalg::Mat3<T> j, q;
				for (std::size_t i = 0; i < 3; ++i)
					for (std::size_t k = 0; k < 3; ++k)
					{
						j(i, k) = m_(i, k);
						q(i, k) = m_(3 + i, k);
					}
				const auto inv = linalg::try_inverse(j, group_detail::tolerance<T>);
				if (!inv)
					return std::unexpected(inv.error());
				const auto a = linalg::apply(*inv, linalg::make_vec(v[0], v[1], v[2]));
				const auto b = linalg::apply(*inv, linalg::make_vec(v[3], v[4], v[5]) - linalg::apply(q, a));
				X result;
				for (std::size_t i = 0; i < 3; ++i)
				{
					result[i] = a.at({i});
					result[3 + i] = b.at({i});
				}
				return result;
			}
			else
			{
				auto inv = linalg::try_inverse(m_, group_detail::tolerance<T>);
				if (!inv)
					return std::unexpected(inv.error());
				return X{linalg::apply(*inv, v.data)};
			}
		}
		[[nodiscard]] auto solve_transpose(const Y& y) const noexcept -> std::expected<Y, NumericError>
		{
			auto inv = linalg::try_inverse(m_, group_detail::tolerance<T>);
			if (!inv)
				return std::unexpected(inv.error());
			return Y{linalg::apply(linalg::dual_map(*inv), y.data)};
		}

	private:
		explicit SmallJacobian(M m) noexcept : m_(m) {}
		M m_;
	};
} // namespace almond::math::lie
