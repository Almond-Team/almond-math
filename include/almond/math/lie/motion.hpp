#pragma once
#include "almond/math/geometry/rigid_motion.hpp"
#include "almond/math/lie/group.hpp"
#include "almond/math/spin/lift.hpp"
namespace almond::math::lie
{
	template <std::size_t N>
	requires(N == 2 || N == 3)
	struct Motion : group_detail::Dimensions<N, true>
	{
		static auto valid(const auto& m) noexcept
		{
			return group_detail::proper(m);
		}
	};
	template <std::size_t N, typename T = float, typename A = void, typename B = A>
	using SE = Group<Motion<N>, T, A, B>;
	template <typename Family, typename T, typename A, typename B>
	requires Family::affine
	[[nodiscard]] auto from_affine(const geometry::Affine<T, A, B, Family::n>& map) noexcept
	{
		using G = Group<Family, T, A, B>;
		typename G::Matrix m;
		constexpr auto n = Family::n;
		for (std::size_t i = 0; i < n; ++i)
		{
			for (std::size_t j = 0; j < n; ++j)
				m(i, j) = map.linear(i, j);
			m(i, n) = map.translation.coordinates().at({i});
		}
		m(n, n) = 1;
		return G::from_matrix(m);
	}
	template <typename T, typename A, typename B>
	[[nodiscard]] auto from_rigid(const geometry::Rigid<T, A, B>& pose) noexcept
	{
		return from_affine<Motion<3>>(geometry::to_affine(pose));
	}
	template <typename T, typename A, typename B>
	[[nodiscard]] auto to_rigid(const SE<3, T, A, B>& g) noexcept
		-> std::expected<geometry::Rigid<T, A, B>, NumericError>
	{
		auto q = linalg::try_rotation(g.linear());
		if (!q)
			return std::unexpected(q.error());
		return geometry::Rigid<T, A, B>{*q, geometry::Displacement<T, B>{g.translation()}};
	}

	template <std::size_t N>
	requires(N >= 2 && N <= 4)
	struct Cover : group_detail::Dimensions<N, false>
	{
		static constexpr bool spin = true;
	};
	template <std::size_t N, detail::SupportedCoefficient T, typename A, typename B>
	class Group<Cover<N>, T, A, B>
	{
	public:
		using Representative =
			std::conditional_t<N == 2, spin::Spin2<T, A, B>,
			                   std::conditional_t<N == 3, spin::Spin3<T, A, B>, spin::Spin4<T, A, B>>>;
		using Matrix = typename SO<N, T, A, B>::Matrix;
		explicit Group(Representative s) noexcept : s_(s) {}
		[[nodiscard]] static auto identity() noexcept -> Group
		requires std::same_as<A, B>
		{
			return Group{Representative::identity()};
		}
		template <typename Rule>
		[[nodiscard]] static auto from_matrix(const Matrix& m, const Rule& rule) noexcept
			-> std::expected<Group, NumericError>
		{
			return spin::lift(m, rule).transform(
				[](auto value)
				{
					return Group{value};
				});
		}
		[[nodiscard]] auto representative() const noexcept -> const Representative&
		{
			return s_;
		}
		[[nodiscard]] auto matrix() const noexcept -> Matrix
		{
			if constexpr (N == 3)
				return linalg::to_matrix(s_.value);
			else
				return s_.matrix();
		}
		[[nodiscard]] auto linear() const noexcept
		{
			return matrix();
		}
		[[nodiscard]] auto apply(const linalg::Vec<T, N, A>& x) const noexcept
		{
			if constexpr (N == 3)
				return spin::apply(s_, x);
			else
				return s_.apply(x);
		}
		template <geometry::SpatialRole Role>
		[[nodiscard]] auto apply(const geometry::SpatialValue<T, A, Role, N>& x) const noexcept
		{
			return geometry::SpatialValue<T, B, Role, N>{apply(x.coordinates())};
		}

	private:
		Representative s_;
	};
	template <std::size_t N, typename T = float, typename A = void, typename B = A>
	using Spin = Group<Cover<N>, T, A, B>;
	template <std::size_t N, typename T, typename A, typename B, typename C>
	[[nodiscard]] auto compose(const Spin<N, T, B, C>& g, const Spin<N, T, A, B>& h) noexcept
		-> std::expected<Spin<N, T, A, C>, NumericError>
	{
		return Spin<N, T, A, C>{spin::compose(g.representative(), h.representative())};
	}
	template <std::size_t N, typename T, typename A, typename B>
	[[nodiscard]] auto inverse(const Spin<N, T, A, B>& g) noexcept -> std::expected<Spin<N, T, B, A>, NumericError>
	{
		return Spin<N, T, B, A>{spin::inverse(g.representative())};
	}
} // namespace almond::math::lie
