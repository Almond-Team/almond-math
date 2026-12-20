#pragma once
#include "almond/math/exterior/map.hpp"
#include "almond/math/ga/homogeneous.hpp"
#include "almond/math/spin/spin3.hpp"

namespace almond::math::spin
{
	struct CanonicalLift {};
	inline constexpr CanonicalLift canonical_lift{};
	template <typename T, typename F = void>
	using Even4 = ga::SparseMV<ga::Ega4<F>, T, 0, 3, 5, 6, 9, 10, 12, 15>;
	template <typename T = float, typename From = void, typename To = From>
	struct Spin4
	{
		using Unit = linalg::UnitQuat<T, From, To>;
		using Matrix = linalg::LinearMap<VectorSpace<4, From>, VectorSpace<4, To>, T>;
		Unit left, right;
		[[nodiscard]] static auto identity() noexcept -> Spin4
		requires std::same_as<From, To>
		{
			return {Unit::identity(), Unit::identity()};
		}
		[[nodiscard]] auto opposite() const noexcept -> Spin4
		{
			return {*Unit::from_quat(-left.raw()), *Unit::from_quat(-right.raw())};
		}
		[[nodiscard]] constexpr auto apply(const linalg::Vec4<T, From>& x) const noexcept -> linalg::Vec4<T, To>
		{
			const auto q = left.raw() * linalg::Quat<T>{x[0], x[1], x[2], x[3]} * linalg::conjugate(right.raw());
			const auto& c = q.coefficients();
			return linalg::make_vec<T, To>(c[0], c[1], c[2], c[3]);
		}
		template <Module Rep>
		requires(Rep == Module::left || Rep == Module::right)
		[[nodiscard]] constexpr auto
		apply(const Element<VectorSpace<2, SpinorTag<Rep, From>>, numbers::Complex<T>>& x) const noexcept
		{
			return linalg::apply(complex_matrix<Rep, From, To>(Rep == Module::left ? left.raw() : right.raw()), x);
		}
		[[nodiscard]] constexpr auto matrix() const noexcept -> Matrix
		{
			Matrix m;
			for (std::size_t j = 0; j < 4; ++j)
			{
				linalg::Vec4<T, From> e;
				e.at({j}) = 1;
				linalg::set_column(m, j, apply(e));
			}
			return m;
		}
		[[nodiscard]] constexpr auto rotor() const noexcept -> Even4<T, From>
		{
			const auto p = (right.raw().coefficients() + left.raw().coefficients()) * T{0.5};
			const auto m = (right.raw().coefficients() - left.raw().coefficients()) * T{0.5};
			return Even4<T, From>{{p[0], m[1], m[2], -p[3], m[3], p[2], -p[1], m[0]}};
		}
		[[nodiscard]] static auto from_rotor(const Even4<T, From>& r) noexcept -> std::expected<Spin4, NumericError>
		{
			const auto& c = r.coefficients();
			linalg::Quat<T> l{c[0] - c[7], -c[6] - c[1], c[5] - c[2], -c[3] - c[4]},
				s{c[0] + c[7], -c[6] + c[1], c[5] + c[2], -c[3] + c[4]};
			if (!is_finite(l) || !is_finite(s))
				return std::unexpected(NumericError::non_finite);
			if (std::abs(linalg::norm(l) - 1) > tolerance || std::abs(linalg::norm(s) - 1) > tolerance)
				return std::unexpected(NumericError::invalid_argument);
			return Spin4{*Unit::from_quat(l), *Unit::from_quat(s)};
		}
		/// Frobenius coefficients on x -> e_i x conjugate(e_j) form the rank-one matrix L R^T.
		[[nodiscard]] static auto lift(const Matrix& m, CanonicalLift) noexcept -> std::expected<Spin4, NumericError>
		{
			if (!detail::finite(m))
				return std::unexpected(NumericError::non_finite);
			auto basis = [](std::size_t i)
			{
				linalg::Vec4<T> e;
				e.at({i}) = 1;
				return linalg::Quat<T>{e};
			};
			linalg::Mat4<T> outer;
			for (std::size_t i = 0; i < 4; ++i)
				for (std::size_t j = 0; j < 4; ++j)
					for (std::size_t k = 0; k < 4; ++k)
					{
						auto term = basis(i) * basis(k) * linalg::conjugate(basis(j));
						for (std::size_t row = 0; row < 4; ++row)
							outer(i, j) += m(row, k) * term.coefficients().at({row}) / 4;
					}
			std::size_t pivot{};
			for (std::size_t j = 1; j < 4; ++j)
				if (linalg::length(linalg::column(outer, j)) > linalg::length(linalg::column(outer, pivot)))
					pivot = j;
			auto l = linalg::try_normalize(linalg::column(outer, pivot));
			if (!l)
				return std::unexpected(l.error());
			for (std::size_t j = 0; j < 4; ++j)
				if (l->at({j}) != 0)
				{
					if (l->at({j}) < 0)
						*l = -*l;
					break;
				}
			auto r = Unit::from_quat(linalg::Quat<T>{linalg::apply(linalg::transpose(outer), *l)});
			if (!r)
				return std::unexpected(r.error());
			Spin4 result{*Unit::from_quat(linalg::Quat<T>{*l}), *r};
			if (!(linalg::frobenius_norm(result.matrix() - m) <= tolerance))
				return std::unexpected(NumericError::invalid_argument);
			return result;
		}

	private:
		static constexpr T tolerance = 128 * std::numeric_limits<T>::epsilon();
	};
	template <typename T, typename A, typename B, typename C>
	[[nodiscard]] auto compose(const Spin4<T, B, C>& g, const Spin4<T, A, B>& h) noexcept -> Spin4<T, A, C>
	{
		return {linalg::compose(g.left, h.left), linalg::compose(g.right, h.right)};
	}
	template <typename T, typename A, typename B>
	[[nodiscard]] auto inverse(const Spin4<T, A, B>& g) noexcept -> Spin4<T, B, A>
	{
		return {linalg::inverse(g.left), linalg::inverse(g.right)};
	}
} // namespace almond::math::spin
