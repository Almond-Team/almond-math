#pragma once
#include <optional>

#include "almond/math/gp/kernels.hpp"
#include "almond/math/linalg/dense_cholesky.hpp"
#include "almond/math/probability/continuous_law.hpp"
#include "almond/math/storage/detail/memory_region.hpp"
namespace almond::math::gp
{
	struct DrawFactor
	{
		std::size_t n{}, rank{};
		double tolerance{};
		Vector columns;
		static auto make(Input matrix, std::size_t n) -> Result<DrawFactor>
		{
			if (!n || matrix.size() / n != n || matrix.size() % n)
				return std::unexpected(NumericError::invalid_argument);
			double peak = 0;
			for (auto v : matrix)
			{
				if (!std::isfinite(v))
					return std::unexpected(NumericError::non_finite);
				peak = std::max(peak, std::abs(v));
			}
			DrawFactor out{n, 0, 64 * std::numeric_limits<double>::epsilon() * double(n) * peak, {}};
			Vector r(matrix.begin(), matrix.end());
			for (std::size_t i = 0; i < n; i++)
				for (std::size_t j = 0; j < i; j++)
					if (std::abs(r[i * n + j] - r[j * n + i]) > out.tolerance)
						return std::unexpected(NumericError::invalid_argument);
			for (; out.rank < n; out.rank++)
			{
				std::size_t pivot = 0;
				for (std::size_t i = 1; i < n; i++)
					if (r[i * n + i] > r[pivot * n + pivot])
						pivot = i;
				auto d = r[pivot * n + pivot];
				if (d <= out.tolerance)
				{
					for (auto v : r)
						if (!(std::abs(v) <= out.tolerance))
							return std::unexpected(NumericError::degenerate);
					break;
				}
				auto start = out.columns.size();
				for (std::size_t i = 0; i < n; i++)
					out.columns.push_back(r[i * n + pivot] / std::sqrt(d));
				for (std::size_t i = 0; i < n; i++)
					for (std::size_t j = 0; j < n; j++)
					{
						r[i * n + j] -= out.columns[start + i] * out.columns[start + j];
						if (!std::isfinite(r[i * n + j]))
							return std::unexpected(NumericError::out_of_range);
					}
			}
			return out;
		}
		auto draw(Input mean, sampling::Stream stream, sampling::Address at) const -> Result<Vector>
		{
			if (mean.size() != n || !sampling::contains_range(at.dimension, 2ull * rank))
				return std::unexpected(NumericError::out_of_range);
			auto normal = probability::ContinuousLaw::normal({1, 1}, 0, 1).value();
			Vector out(mean.begin(), mean.end());
			for (std::size_t j = 0; j < rank; j++)
			{
				auto sample = normal.sample(stream, at);
				if (!sample)
					return std::unexpected(sample.error());
				for (std::size_t i = 0; i < n; i++)
					out[i] += columns[n * j + i] * sample->value;
				if (j + 1 < rank)
					at.dimension += 2;
			}
			for (double v : out)
				if (!std::isfinite(v))
					return std::unexpected(NumericError::non_finite);
			return out;
		}
	};
	struct Forecast
	{
		Vector mean, covariance, latent, observation;
		auto factor() const
		{
			return DrawFactor::make(covariance, mean.size());
		}
	};
	struct Revision
	{
		std::uint64_t inputs, kernel, noise;
		bool operator==(const Revision&) const = default;
	};
	class Model
	{
		using Factor = linalg::DenseCholesky<double>;
		std::optional<Factor> factor_;
		Vector alpha_, centered_;
		Revision version_{};
		double shift_{};
		std::size_t count_{};
		auto solve(Input rhs, std::size_t cols, linalg::TriangularSolve mode) const -> Result<Vector>
		{
			const auto n = factor_->size();
			if (!cols || rhs.size() / cols != n || rhs.size() % cols)
				return std::unexpected(NumericError::invalid_argument);
			Vector result(rhs.size()), scratch(rhs.size());
			auto ok =
				factor_->solve(MatrixView<const double>::make(rhs, n, cols, cols, 1).value(),
				               MatrixView<double>::make(std::span(result), n, cols, cols, 1).value(), scratch, mode);
			if (!ok)
				return std::unexpected(ok.error());
			return result;
		}

	public:
		auto prepare(Input covariance, Input noise, double jitter, Revision version) -> Result<void>
		{
			auto n = noise.size();
			if (!(jitter >= 0 && std::isfinite(jitter)))
				return std::unexpected(NumericError::invalid_argument);
			auto valid = DrawFactor::make(covariance, n);
			if (!valid)
				return std::unexpected(valid.error());
			Vector matrix(covariance.begin(), covariance.end());
			for (std::size_t i = 0; i < n; i++)
			{
				if (!(noise[i] >= 0 && std::isfinite(noise[i])))
					return std::unexpected(NumericError::invalid_argument);
				matrix[i * n + i] += noise[i] + jitter;
			}
			auto factor = Factor::make(
				MatrixView<const double>::make(std::span<const double>(matrix), n, n, n, 1).value(), valid->tolerance);
			if (!factor)
				return std::unexpected(factor.error());
			factor_ = std::move(*factor);
			version_ = version;
			shift_ = jitter;
			count_++;
			alpha_.clear();
			centered_.clear();
			return {};
		}
		auto update(Input y, Input prior, Revision version) -> Result<void>
		{
			if (!factor_ || version_ != version || y.size() != factor_->size() || prior.size() != y.size())
				return std::unexpected(NumericError::invalid_argument);
			Vector b(y.size());
			for (std::size_t i = 0; i < b.size(); i++)
				b[i] = y[i] - prior[i];
			auto a = solve(b, 1, linalg::TriangularSolve::both);
			if (!a)
				return std::unexpected(a.error());
			alpha_ = std::move(*a);
			centered_ = std::move(b);
			return {};
		}
		auto ready(Revision v) const noexcept
		{
			return factor_ && version_ == v && !alpha_.empty();
		}
		auto factorizations() const noexcept
		{
			return count_;
		}
		auto jitter() const noexcept
		{
			return shift_;
		}
		auto bytes() const noexcept
		{
			return sizeof(double) *
			       ((factor_ ? factor_->size() * factor_->size() : 0) + alpha_.capacity() + centered_.capacity());
		}
		auto alpha() const& noexcept -> Input
		{
			return alpha_;
		}
		auto alpha() const&& = delete;
		auto log_likelihood(Revision v) const -> Result<double>
		{
			if (!ready(v))
				return std::unexpected(NumericError::invalid_argument);
			auto value = -.5 * (std::inner_product(alpha_.begin(), alpha_.end(), centered_.begin(), 0.) +
			                    factor_->log_determinant() + double(alpha_.size()) * std::log(2 * std::numbers::pi));
			if (!std::isfinite(value))
				return std::unexpected(NumericError::out_of_range);
			return value;
		}
		auto derivative(Input delta, Revision v) const -> Result<double>
		{
			if (!ready(v))
				return std::unexpected(NumericError::invalid_argument);
			const auto n = alpha_.size();
			auto solved = solve(delta, n, linalg::TriangularSolve::both);
			if (!solved)
				return std::unexpected(solved.error());
			double score = 0;
			for (std::size_t i = 0; i < n; i++)
			{
				score -= (*solved)[i * n + i];
				for (std::size_t j = 0; j < n; j++)
					score += alpha_[i] * alpha_[j] * delta[i * n + j];
			}
			if (!std::isfinite(score))
				return std::unexpected(NumericError::out_of_range);
			return score / 2;
		}
		/// cross is training by test, test covariance is test by test. All row-major.
		/// Mean-only prediction for a row-major training by query cross covariance.
		/// Supply m disjoint doubles. No temporary workspace. Discard output on arithmetic error.
		auto predict_mean_into(Input cross, Input prior, Revision v, std::span<double> mean) const noexcept
			-> Result<void>
		{
			const auto m = prior.size();
			if (!ready(v) || m == 0 || mean.size() != m || cross.size() % m || cross.size() / m != alpha_.size())
				return std::unexpected(NumericError::invalid_argument);
			auto region = [](Input a)
			{
				return storage::detail::Region{storage::detail::address(a.data()), 0, a.size_bytes(), 1};
			};
			for (Input input : {cross, prior, Input(alpha_)})
				if (storage::detail::intersects(region(input), region(mean)))
					return std::unexpected(NumericError::invalid_argument);
			std::ranges::copy(prior, mean.begin());
			for (std::size_t k = 0; k < alpha_.size(); ++k)
				for (std::size_t i = 0; i < m; ++i)
					mean[i] += cross[k * m + i] * alpha_[k];
			for (auto value : mean)
				if (!std::isfinite(value))
					return std::unexpected(NumericError::non_finite);
			return {};
		}
		auto predict_mean(Input cross, Input prior, Revision v) const -> Result<Vector>
		{
			Vector mean(prior.size());
			if (auto status = predict_mean_into(cross, prior, v, mean); !status)
				return std::unexpected(status.error());
			return mean;
		}
		auto predict(Input cross, Input test, Input mean, Input noise, Revision v) const -> Result<Forecast>
		{
			const auto n = alpha_.size(), m = mean.size();
			if (!ready(v) || !m || noise.size() != m || test.size() / m != m || test.size() % m)
				return std::unexpected(NumericError::invalid_argument);
			auto lower = solve(cross, m, linalg::TriangularSolve::lower);
			if (!lower)
				return std::unexpected(lower.error());
			auto prediction = predict_mean(cross, mean, v);
			if (!prediction)
				return std::unexpected(prediction.error());
			Forecast out{std::move(*prediction), Vector(test.begin(), test.end()), Vector(m), Vector(m)};
			for (std::size_t i = 0; i < m; i++)
			{
				if (!(noise[i] >= 0 && std::isfinite(noise[i])))
					return std::unexpected(NumericError::invalid_argument);
				for (std::size_t j = 0; j < m; j++)
					for (std::size_t k = 0; k < n; k++)
						out.covariance[i * m + j] -= (*lower)[k * m + i] * (*lower)[k * m + j];
				auto& d = out.covariance[i * m + i];
				auto tolerance = 64 * std::numeric_limits<double>::epsilon() * double(n) * std::abs(test[i * m + i]);
				if (d < -tolerance)
					return std::unexpected(NumericError::degenerate);
				if (d < 0)
					d = 0;
				out.latent[i] = d;
				out.observation[i] = d + noise[i];
				if (!std::isfinite(out.observation[i]))
					return std::unexpected(NumericError::out_of_range);
			}
			auto check = out.factor();
			if (!check)
				return std::unexpected(check.error());
			return out;
		}
	};
} // namespace almond::math::gp
