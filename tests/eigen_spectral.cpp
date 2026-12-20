#include <cmath>
#include <limits>

#include "almond/math/geometry/registration.hpp"
#include "almond/math/geometry/subspace_relations.hpp"
#include "almond/math/interop/eigen_spectral.hpp"
#include "runtime_cases.hpp"

namespace almond::math::tests
{
	namespace
	{
		using namespace linalg;
		template <typename Matrix>
		auto close_matrix(const Matrix& a, const Matrix& b) -> bool
		{
			using T = typename Matrix::coefficient_type;
			return frobenius_norm(a - b) <= 256 * std::numeric_limits<T>::epsilon() * (1 + frobenius_norm(b));
		}

		template <typename V, typename W, typename T>
		auto check_svd(const LinearMap<V, W, T>& a, std::size_t rank) -> bool
		{
			const auto f = svd(interop::eigen_spectral<T>(), a);
			if (!f || f->rank.count != rank || f->rank.method != RankMethod::singular_values ||
			    !std::ranges::is_sorted(f->values, std::greater<>{}))
				return false;
			using Inner = typename ThinSVD<V, W, T>::Inner;
			const auto id = identity<Inner, T>();
			if (!close_matrix(compose(transpose(f->u), f->u), id) || !close_matrix(compose(transpose(f->v), f->v), id))
				return false;
			auto diagonal = id;
			for (std::size_t j = 0; j < f->n; ++j)
				diagonal(j, j) = f->values.at(j);
			if (!close_matrix(compose(compose(f->u, diagonal), transpose(f->v)), a))
				return false;
			const auto plus = f->pseudoinverse();
			if (!plus)
				return false;
			const auto image = compose(a, *plus);
			const auto source = compose(*plus, a);
			if (!close_matrix(compose(image, a), a) || !close_matrix(compose(source, *plus), *plus) ||
			    !close_matrix(transpose(image), image) || !close_matrix(transpose(source), source))
				return false;
			const auto polar = f->right_polar(PolarPolicy::partial_isometry);
			if (!polar || !close_matrix(compose(polar->isometry, polar->positive), a) ||
			    !close_matrix(polar->positive, transpose(polar->positive)) || polar->unique != (rank == f->n))
				return false;
			auto strict = f->right_polar(PolarPolicy::require_full_rank);
			return strict.has_value() == (rank == f->n);
		}

		template <typename T>
		auto spectral_cases() -> bool
		{
			Mat<3, 2, T> tall;
			tall(0, 0) = 1;
			tall(1, 1) = 2;
			tall(2, 0) = 2;
			tall(2, 1) = -3;
			if (!check_svd(tall, 2) || !check_svd(transpose(tall), 2))
				return false;
			Mat2<T> singular;
			singular(0, 0) = 3;
			if (!check_svd(singular, 1) || !check_svd(identity<VectorSpace<3>, T>() * T{2}, 3))
				return false;
			const auto f = svd(interop::eigen_spectral<T>(), singular);
			if (!f)
				return false;
			const auto plus = f->pseudoinverse();
			const auto complete = f->right_polar(PolarPolicy::complete_orthogonal);
			if (!complete || complete->unique || !plus ||
			    std::abs((*plus)(0, 0) - T{1} / 3) > std::numeric_limits<T>::epsilon() || (*plus)(1, 1) != 0 ||
			    !close_matrix(compose(transpose(complete->isometry), complete->isometry),
			                  identity<VectorSpace<2>, T>()))
				return false;
			Mat2<T> reflected;
			reflected(0, 0) = -2;
			reflected(1, 1) = 1;
			const auto r = svd(interop::eigen_spectral<T>(), reflected);
			if (!r)
				return false;
			const auto polar = r->right_polar(PolarPolicy::require_full_rank);
			const auto rotation = r->nearest_rotation();
			return polar && rotation && determinant(polar->isometry) < 0 && determinant(*rotation) > 0 &&
			       polar->positive(0, 0) == 2 && polar->positive(1, 1) == 1;
		}
		template <typename T>
		auto angles() -> bool
		{
			using V = VectorSpace<3>;
			using S = geometry::Subspace<V, T, 2>;
			auto g = identity<V, T>();
			const auto x = column(g, 0), y = column(g, 1), z = column(g, 2);
			auto xy = S::make({x, y}), yz = S::make({y, z});
			auto f = geometry::principal_angles(interop::eigen_spectral<T>(), *xy, *yz);
			g(0, 2) = g(2, 0) = T{0.5};
			auto line = geometry::Subspace<V, T, 1>::make({z});
			auto oblique = geometry::principal_angles(interop::eigen_spectral<T>(), *xy, *line, g);
			const auto eps = std::sqrt(32 * std::numeric_limits<T>::epsilon());
			return f && f->count == 2 && std::abs(f->radians[0]) < eps &&
			       std::abs(f->radians[1] - std::acos(T{})) < eps && oblique && oblique->count == 1 &&
			       std::abs(oblique->radians[0] - std::acos(T{0.5})) < eps;
		}
		template <typename T>
		auto registration_control() -> bool
		{
			using P = geometry::Point<T, void>;
			std::array<P, 4> a{}, b{};
			auto mean = make_vec(T{0.25}, T{0.25}, T{0.25});
			Mat3<T> cross;
			for (size_t i = 0; i < 4; ++i)
			{
				Vec3<T> p;
				if (i)
					p[i - 1] = 1;
				auto q = make_vec(-2 * p[1], 2 * p[0], 2 * p[2]);
				a[i] = P{p};
				b[i] = P{q + make_vec(T{1}, T{2}, T{-1})};
				for (size_t j = 0; j < 3; ++j)
					for (size_t k = 0; k < 3; ++k)
						cross(j, k) += q[j] * (p[k] - mean[k]);
			}
			auto result =
				geometry::register_points<lie::Similarity<3>>(std::span{std::as_const(a)}, std::span{std::as_const(b)});
			auto ref = svd(interop::eigen_spectral<T>(), cross);
			if (!ref || !result)
				return false;
			auto rotation = ref->nearest_rotation();
			T scale = (ref->values[0] + ref->values[1] + ref->values[2]) / T{2.25};
			return rotation && close_matrix(result->pose.linear(), (*rotation) * scale);
		}
	} // namespace
	auto eigen_spectral() -> bool
	{
		return registration_control<float>() && registration_control<double>() && angles<float>() && angles<double>() &&
		       spectral_cases<float>() && spectral_cases<double>();
	}
} // namespace almond::math::tests
