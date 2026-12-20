#pragma once
#include "almond/math/lie/matrix_functions.hpp"
#include "almond/math/lie/spin.hpp"
namespace almond::math::lie
{
	namespace rotation_detail
	{
		template <typename F, typename T, typename A>
		auto triple(const Tangent<F, T, A>& x, std::size_t offset) noexcept
		{
			return linalg::make_vec<T, A>(x[offset], x[offset + 1], x[offset + 2]);
		}
		template <typename T, typename A>
		auto signed_log(const linalg::UnitQuat<T, A>& q) noexcept -> std::expected<linalg::Vec3<T>, NumericError>
		{
			const auto v = q.raw().imaginary();
			const auto w = q.raw().real();
			const auto s = linalg::length(v);
			if (w < 0 && s <= 8 * std::numeric_limits<T>::epsilon())
				return std::unexpected(NumericError::branch_cut);
			return s == 0 ? v : v * (std::atan2(s, w) / s);
		}
		template <typename T>
		auto planar(T theta) noexcept
		{
			const T s = std::sin(theta / 2);
			const T sinc = theta == 0 ? T{1} : std::sin(theta) / theta;
			return std::pair{sinc, theta == 0 ? T{} : 2 * s * (s / theta)};
		}
	} // namespace rotation_detail
	template <typename F, typename T, typename A>
	[[nodiscard]] auto exp(const Tangent<F, T, A>& x) noexcept -> std::expected<Group<F, T, A>, NumericError>
	{
		using G = Group<F, T, A>;
		using namespace rotation_detail;
		for (std::size_t i = 0; i < x.size; ++i)
			if (!std::isfinite(x[i]))
				return std::unexpected(NumericError::non_finite);
		if constexpr (std::same_as<F, Cover<2>>)
			return G{*spin::Spin2<T, A>::rotation(x[0])};
		else if constexpr (std::same_as<F, Rotation<2>> || std::same_as<F, Motion<2>>)
		{
			auto m = G::identity().matrix();
			m(0, 0) = m(1, 1) = std::cos(x[0]);
			m(1, 0) = std::sin(x[0]);
			m(0, 1) = -m(1, 0);
			if constexpr (F::affine)
			{
				const auto [a, b] = planar(x[0]);
				m(0, 2) = a * x[1] - b * x[2];
				m(1, 2) = b * x[1] + a * x[2];
			}
			return G::from_matrix(m);
		}
		else if constexpr (std::same_as<F, Cover<3>> || std::same_as<F, Rotation<3>>)
		{
			auto q = linalg::exp_rotation(triple(x, 0));
			if (!q)
				return std::unexpected(q.error());
			if constexpr (F::spin)
				return G{spin::Spin3<T, A>{*q}};
			else
				return G::from_matrix(linalg::to_matrix(*q));
		}
		else if constexpr (std::same_as<F, Motion<3>>)
		{
			auto pose = geometry::exp_rigid(geometry::RigidTangent<T, A>{triple(x, 0), triple(x, 3)});
			if (!pose)
				return std::unexpected(pose.error());
			return from_rigid(*pose);
		}
		else if constexpr (std::same_as<F, Cover<4>>)
		{
			auto l = linalg::exp_rotation(triple(x, 0) * T{2}), r = linalg::exp_rotation(triple(x, 3) * T{2});
			if (!l || !r)
				return std::unexpected(NumericError::out_of_range);
			return G{spin::Spin4<T, A>{*l, *r}};
		}
		else if constexpr (std::same_as<F, Rotation<4>>)
		{
			auto lifted = vee<Cover<4>>(hat(x));
			if (!lifted)
				return std::unexpected(lifted.error());
			return lie::exp(*lifted).and_then(
				[](auto s)
				{
					return G::from_matrix(s.matrix());
				});
		}
		else
			return matrix_exp(x);
	}
	template <typename F, typename T, typename A>
	[[nodiscard]] auto log(const Group<F, T, A>& g) noexcept -> std::expected<Tangent<F, T, A>, NumericError>
	{
		using namespace rotation_detail;
		constexpr auto tol = 8 * std::numeric_limits<T>::epsilon();
		Tangent<F, T, A> x;
		if constexpr (std::same_as<F, Cover<2>>)
		{
			const auto z = g.representative().raw();
			if (z.real < 0 && std::abs(z.imaginary) <= tol)
				return std::unexpected(NumericError::branch_cut);
			x[0] = 2 * std::atan2(z.imaginary, z.real);
		}
		else if constexpr (std::same_as<F, Rotation<2>> || std::same_as<F, Motion<2>>)
		{
			const auto& m = g.matrix();
			if (m(0, 0) < 0 && std::abs(m(1, 0)) <= tol)
				return std::unexpected(NumericError::branch_cut);
			x[0] = std::atan2(m(1, 0), m(0, 0));
			if constexpr (F::affine)
			{
				const auto [a, b] = planar(x[0]);
				const T d = a * a + b * b;
				x[1] = (a * m(0, 2) + b * m(1, 2)) / d;
				x[2] = (a * m(1, 2) - b * m(0, 2)) / d;
			}
		}
		else if constexpr (std::same_as<F, Cover<3>>)
		{
			auto v = signed_log(g.representative().value);
			if (!v)
				return std::unexpected(v.error());
			for (std::size_t i = 0; i < 3; ++i)
				x[i] = 2 * v->at({i});
		}
		else if constexpr (std::same_as<F, Rotation<3>> || std::same_as<F, Motion<3>>)
		{
			const auto q = linalg::try_rotation(g.linear());
			if (!q)
				return std::unexpected(q.error());
			if (std::abs(q->raw().real()) <= tol)
				return std::unexpected(NumericError::branch_cut);
			const auto angular = linalg::log_rotation(*q);
			for (std::size_t i = 0; i < 3; ++i)
				x[i] = angular.at({i});
			if constexpr (F::affine)
			{
				auto twist =
					geometry::log_rigid(geometry::Rigid<T, A>{*q, geometry::Displacement<T, A>{g.translation()}});
				if (!twist)
					return std::unexpected(twist.error());
				for (std::size_t i = 0; i < 3; ++i)
					x[i + 3] = twist->linear.at({i});
			}
		}
		else if constexpr (std::same_as<F, Cover<4>>)
		{
			auto l = signed_log(g.representative().left), r = signed_log(g.representative().right);
			if (!l || !r)
				return std::unexpected(NumericError::branch_cut);
			for (std::size_t i = 0; i < 3; ++i)
			{
				x[i] = l->at({i});
				x[i + 3] = r->at({i});
			}
		}
		else if constexpr (std::same_as<F, Rotation<4>>)
		{
			auto s = Spin<4, T, A>::from_matrix(g.matrix(), spin::Spin4<T, A>::identity());
			if (!s)
				return std::unexpected(NumericError::branch_cut);
			auto v = lie::log(*s);
			if (!v)
				return std::unexpected(v.error());
			return vee<F>(hat(*v));
		}
		else
			return matrix_log(g);
		if (!detail::finite(hat(x)))
			return std::unexpected(NumericError::out_of_range);
		return x;
	}
} // namespace almond::math::lie
