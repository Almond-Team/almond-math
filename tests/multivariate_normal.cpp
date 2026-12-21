#include "almond/math/probability/multivariate_normal.hpp"

namespace almond::math::tests
{
	auto multivariate_law() -> bool
	{
		using Law = probability::MultivariateNormal<VectorSpace<2>>;
		using Line = probability::MultivariateNormal<VectorSpace<2>, VectorSpace<1>>;
		constexpr probability::Support domain{15, 1};
		const auto mean = linalg::make_vec(1., -2.);
		Law::Matrix matrix{};
		const auto point = Law::from_covariance(domain, mean, matrix);
		if (!point || point->rank().count || point->pdf(mean) != std::unexpected(NumericError::singular) ||
		    (*point->sample({}, {}))[0] != 1)
			return false;
		matrix(0, 0) = 1;
		matrix(0, 1) = matrix(1, 0) = 2;
		matrix(1, 1) = 4;
		const auto one = Law::from_covariance(domain, {}, matrix);
		Line::Columns v{};
		v(0, 0) = 1;
		v(1, 0) = 2;
		const auto line = Line::from_factor(domain, {}, v);
		if (!one || !line || line->rank().count != 1 || one->rank().count != 1 || linalg::cholesky(matrix) ||
		    line->log_pdf(mean) != std::unexpected(NumericError::singular))
			return false;
		for (unsigned i = 0; i < 256; ++i)
		{
			const auto x = line->sample({}, {i}), y = one->sample({}, {i});
			if (!x || !y || (*x)[1] != 2 * (*x)[0] || std::abs((*y)[1] - 2 * (*y)[0]) > 1e-14)
				return false;
		}
		matrix(1, 1) = 3;
		if (Law::from_covariance(domain, mean, matrix))
			return false;
		matrix(0, 1) = matrix(1, 0) = 0;
		matrix(1, 1) = -1e-10;
		const auto approximate = linalg::psd_factor(matrix, {1e-9, 0});
		if (!approximate || approximate->rank.count != 1 || approximate->rank.threshold != 1e-9 ||
		    linalg::psd_factor(matrix))
			return false;
		matrix(0, 0) = 4;
		matrix(0, 1) = matrix(1, 0) = 2;
		matrix(1, 1) = 5;
		const auto law = Law::from_covariance(domain, mean, matrix);
		if (!law || law->rank().count != 2 || std::abs(law->pdf(mean)->value() - 1 / (8 * std::numbers::pi)) > 1e-14)
			return false;
		const auto cov = linalg::compose(law->factor(), linalg::transpose(law->factor()));
		if (linalg::frobenius_norm(cov - matrix) > 1e-12)
			return false;
		Law::Matrix observed{};
		constexpr unsigned repeats = 16, count = 4096;
		for (unsigned r = 0; r < repeats; ++r)
			for (unsigned id = 0; id < count; ++id)
			{
				const auto x = law->sample({123456789, r}, {id});
				if (!x)
					return false;
				const auto delta = *x - mean;
				for (std::size_t i = 0; i < 2; ++i)
					for (std::size_t j = 0; j < 2; ++j)
						observed(i, j) += delta[i] * delta[j];
			}
		for (std::size_t i = 0; i < 2; ++i)
			for (std::size_t j = 0; j < 2; ++j)
			{
				const double variance = matrix(i, i) * matrix(j, j) + matrix(i, j) * matrix(i, j);
				if (std::abs(observed(i, j) / (count * repeats) - matrix(i, j)) >
				    6 * std::sqrt(variance / (count * repeats)))
					return false;
			}
		return true;
	}
} // namespace almond::math::tests
