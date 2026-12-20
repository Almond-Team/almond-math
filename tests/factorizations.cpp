#include <cmath>
#include <limits>

#include "almond/math/linalg/cholesky.hpp"
#include "almond/math/linalg/least_squares.hpp"
#include "almond/math/linalg/metric.hpp"
#include "almond/math/linalg/qr.hpp"
#include "almond/math/linalg/spectral.hpp"
#include "almond/math/linalg/symmetric_eigen.hpp"
#include "runtime_cases.hpp"

namespace almond::math::tests
{
	namespace
	{
		using namespace linalg;
		template <typename T>
		auto near_value(T a, T b) -> bool
		{
			return std::abs(a - b) <= T{128} * std::numeric_limits<T>::epsilon() * (1 + std::abs(b));
		}
		template <QRSize Size, std::size_t M, std::size_t N, typename T>
		auto check_qr(const Mat<M, N, T>& a, Pivoting pivoting) -> bool
		{
			const auto f = qr<Size>(a, pivoting);
			if (!f)
				return false;
			const auto gram = compose(transpose(f->q), f->q);
			const auto product = compose(f->q, f->r);
			constexpr auto count = Size == QRSize::thin ? std::min(M, N) : M;
			for (std::size_t i = 0; i < count; ++i)
			{
				for (std::size_t j = 0; j < count; ++j)
					if (!near_value(gram(i, j), T(i == j)))
						return false;
				for (std::size_t j = 0; j < std::min(i, N); ++j)
					if (f->r(i, j) != 0)
						return false;
			}
			for (std::size_t j = 0; j < N; ++j)
			{
				const auto original = f->permutation.at(j);
				if (original >= N || (pivoting == Pivoting::none && original != j) ||
				    std::ranges::count(f->permutation, original) != 1)
					return false;
				for (std::size_t i = 0; i < M; ++i)
					if (!near_value(product(i, j), a(i, original)))
						return false;
			}
			return true;
		}
		template <typename T>
		auto qr_cases() -> bool
		{
			Mat<4, 2, T> tall;
			tall(0, 0) = 1;
			tall(1, 0) = -2;
			tall(3, 0) = 1;
			tall(0, 1) = 3;
			tall(2, 1) = 5;
			tall(3, 1) = -1;
			const auto pivoted = qr(tall);
			if (!pivoted || pivoted->permutation.front() != 1)
				return false;
			auto dependent = tall;
			for (std::size_t i = 0; i < 4; ++i)
				dependent(i, 1) = T{3} * dependent(i, 0);
			for (auto mode : {Pivoting::none, Pivoting::columns})
			{
				auto check = [&](const auto& a)
				{
					return check_qr<QRSize::thin>(a, mode) && check_qr<QRSize::full>(a, mode);
				};
				if (!check(tall) || !check(transpose(tall)) || !check(dependent) || !check(Mat<3, 3, T>{}))
					return false;
			}
			tall(1, 0) = std::numeric_limits<T>::quiet_NaN();
			const auto failure = qr(tall);
			return !failure && failure.error() == NumericError::non_finite;
		}
		template <typename T>
		auto rank_cases() -> bool
		{
			Mat<3, 2, T> a;
			a(0, 0) = a(1, 1) = a(2, 0) = a(2, 1) = 1;
			Mat<3, 2, T> b;
			b(0, 0) = 1;
			b(1, 0) = 2;
			b(2, 0) = 4;
			b(0, 1) = 2;
			b(1, 1) = -3;
			b(2, 1) = -1;
			const auto f = qr(a);
			if (!f)
				return false;
			const auto x = least_squares(*f, b);
			const auto single = least_squares(*f, column(b, 0));
			if (!x || !single || !near_value((*x)(0, 0), T{4} / 3) || !near_value((*x)(1, 0), T{7} / 3) ||
			    !near_value((*x)(0, 1), T{2}) || !near_value((*x)(1, 1), T{-3}) || (*single)[0] != (*x)(0, 0))
				return false;
			const auto residual = compose(transpose(a), compose(a, *x) - b);
			if (!near_value(frobenius_norm(residual), T{}))
				return false;
			Mat2<T> diagonal;
			diagonal(0, 0) = 1;
			diagonal(1, 1) = static_cast<T>(1e-8);
			const auto tolerance = RankTolerance<T>{0, static_cast<T>(1e-6)};
			const auto first = numerical_rank(*qr(diagonal), tolerance);
			const auto scaled = numerical_rank(*qr(diagonal * T{100}), tolerance);
			const auto fine = numerical_rank(*qr(diagonal), {0, static_cast<T>(1e-10)});
			if (!first || !scaled || !fine || first->count != 1 || scaled->count != 1 || fine->count != 2 ||
			    !near_value(scaled->scale, T{100}) || first->threshold != tolerance.relative ||
			    numerical_rank(*f, {-1, 0}))
				return false;
			Mat2<T> off;
			off(0, 1) = 3;
			if (numerical_rank(*qr(off, Pivoting::none))->count != 1)
				return false;
			auto dependent = least_squares(*qr(off), off);
			if (dependent || dependent.error() != NumericError::singular)
				return false;
			off(1, 0) = 1;
			const auto restored = least_squares(*qr(off), off);
			return restored && near_value((*restored)(0, 0), T{1}) && near_value((*restored)(1, 1), T{1});
		}
		template <typename T>
		auto spd_cases() -> bool
		{
			Mat2<T> g;
			g(0, 0) = g(0, 1) = g(1, 0) = 1;
			g(1, 1) = 2;
			const auto f = cholesky(g);
			if (!f)
				return false;
			const auto reconstructed = compose(f->lower, transpose(f->lower));
			const auto id = identity<VectorSpace<2>, T>();
			const auto inv = f->solve(id);
			if (!inv || frobenius_norm(reconstructed - g) != 0 || frobenius_norm(compose(g, *inv) - id) != 0)
				return false;
			g(1, 1) = -1;
			g(1, 0) = g(0, 1) = 0;
			const auto indefinite = cholesky(g);
			g(0, 1) = 1;
			const auto asymmetric = cholesky(g);
			g(0, 0) = std::numeric_limits<T>::infinity();
			const auto invalid = cholesky(g);
			return !indefinite && indefinite.error() == NumericError::degenerate && !asymmetric &&
			       asymmetric.error() == NumericError::invalid_argument && !invalid &&
			       invalid.error() == NumericError::non_finite;
		}
		template <typename T>
		auto eigen_cases() -> bool
		{
			Mat2<T> indefinite;
			indefinite(0, 1) = indefinite(1, 0) = 1;
			const auto fail = symmetric_eigen(indefinite, 0);
			if (fail || fail.error() != NumericError::no_convergence)
				return false;
			const auto spectrum = symmetric_eigen(indefinite);
			if (!spectrum || spectrum->values.front() != 1 || spectrum->values.back() != -1)
				return false;
			const auto signature = spectrum->inertia();
			if (!signature || signature->positive != 1 || signature->negative != 1 || signature->zero != 0)
				return false;
			Mat3<T> a;
			a(0, 0) = 2;
			a(1, 1) = 5;
			a(2, 2) = 3;
			a(0, 1) = a(1, 0) = 1;
			a(1, 2) = a(2, 1) = -2;
			const auto decomposition = symmetric_eigen(a);
			if (!decomposition)
				return false;
			const auto& q = decomposition->vectors;
			const auto gram = compose(transpose(q), q);
			const auto aq = compose(a, q);
			for (std::size_t i = 0; i < 3; ++i)
				for (std::size_t j = 0; j < 3; ++j)
				{
					if (!near_value(gram(i, j), T(i == j)) ||
					    !near_value(aq(i, j), q(i, j) * decomposition->values.at(j)))
						return false;
				}
			a(0, 1) = 2;
			if (symmetric_eigen(a))
				return false;
			return symmetric_eigen(Mat3<T>{}, 0)->inertia()->zero == 3;
		}
		template <typename T>
		auto metric_cases() -> bool
		{
			using Space = VectorSpace<2>;
			using G = Metric<Space, T>;
			Mat2<T> m;
			m(0, 0) = m(0, 1) = m(1, 0) = 1;
			m(1, 1) = 2;
			const auto form = G::make(m);
			if (!form || !form->positive_definite())
				return false;
			Element<Space, T> x;
			x[0] = 1;
			x[1] = 2;
			const auto alpha = form->lower(x);
			const auto y = form->raise(alpha);
			const auto dual = form->contract(alpha, alpha);
			if (alpha[0] != 3 || alpha[1] != 5 || form->contract(x, x) != 13 || !y || !near_value((*y)[0], T{1}) ||
			    !near_value((*y)[1], T{2}) || !dual || !near_value(*dual, T{13}))
				return false;
			const auto inverse = form->inverse();
			if (!inverse || !near_value((*inverse)(0, 1), T{-1}))
				return false;
			const auto id = identity<Space, T>();
			const auto euclidean = G::make(id);
			m = id;
			m(0, 0) = 2;
			const auto weighted = G::make(m);
			const auto adj = metric_adjoint(id, *weighted, *euclidean);
			if (!adj || (*adj)(0, 0) != T{0.5} || (*adj)(1, 1) != 1 || dual_map(id)(0, 0) != 1)
				return false;
			m = id;
			m(1, 1) = -1;
			const auto lorentz = G::make(m);
			x[1] = 1;
			if (!lorentz || lorentz->contract(x, x) != 0 || lorentz->positive_definite() || lorentz->inertia().zero)
				return false;
			m(1, 1) = 0;
			const auto singular = G::make(m);
			x[0] = 0;
			return singular && singular->inertia().zero == 1 && singular->lower(x)[1] == 0 && !singular->raise(alpha) &&
			       !singular->inverse() && !metric_adjoint(id, *euclidean, *singular);
		}
		template <typename T>
		auto native_cases() -> bool
		{
			constexpr SpectralProvider<T> provider{};
			static_assert(!provider);
			const auto matrix = identity<VectorSpace<3>, T>();
			const auto result = svd(provider, matrix);
			return !result && result.error() == NumericError::unavailable && qr(matrix) && cholesky(matrix);
		}
	} // namespace
	auto factorizations() -> bool
	{
		return native_cases<float>() && native_cases<double>() && metric_cases<float>() && metric_cases<double>() &&
		       eigen_cases<float>() && eigen_cases<double>() && spd_cases<float>() && spd_cases<double>() &&
		       rank_cases<float>() && rank_cases<double>() && qr_cases<float>() && qr_cases<double>();
	}
} // namespace almond::math::tests
