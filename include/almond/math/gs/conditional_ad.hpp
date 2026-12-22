#pragma once

#include "almond/math/gs/conditional.hpp"
#include "almond/math/gs/refinement.hpp"
#include "almond/math/lie/algebra.hpp"

namespace almond::math::gs
{
	/// Full symmetric blocks use the Frobenius pairing. A packed off-diagonal
	/// coefficient has the sum of the two mirrored cotangents.
	template <class X, class U, detail::SupportedCoefficient T>
	struct ConditionalVariation
	{
		probability::GaussianBlocks<X, U, T> blocks{};
		Element<U, T> observation{};
		T alpha{}, lambda_t{}, lambda_d{}, lambda_opa{};
	};

	template <class X, detail::SupportedCoefficient T>
	struct ConditionalOutputVariation
	{
		Element<X, T> mean{};
		linalg::LinearMap<X, X, T> covariance{};
		T log_peak{}, log_weight{}, alpha{}, time_weight{}, direction_weight{};
	};

	namespace conditioning_detail
	{
		template <class A, class B, class T>
		auto outer_product(const Element<A, T>& x, const Element<B, T>& y) noexcept
		{
			linalg::LinearMap<B, A, T> result;
			for (std::size_t i = 0; i < space_traits<A>::dimension; ++i)
				for (std::size_t j = 0; j < space_traits<B>::dimension; ++j)
					result(i, j) = x[i] * y[j];
			return result;
		}
		template <class V, class T>
		auto symmetric(const linalg::LinearMap<V, V, T>& g) noexcept
		{
			return g * T{.5} + linalg::transpose(g) * T{.5};
		}
		template <class X, class U, class T>
		auto finite(const ConditionalVariation<X, U, T>& v) noexcept -> bool
		{
			return detail::finite(v.blocks.mean_x) && detail::finite(v.blocks.mean_u) && detail::finite(v.blocks.xx) &&
			       detail::finite(v.blocks.xu) && detail::finite(v.blocks.uu) && detail::finite(v.observation) &&
			       std::isfinite(v.alpha) && std::isfinite(v.lambda_t) && std::isfinite(v.lambda_d) &&
			       std::isfinite(v.lambda_opa);
		}
		template <class X, class T>
		auto finite(const ConditionalOutputVariation<X, T>& v) noexcept -> bool
		{
			return detail::finite(v.mean) && detail::finite(v.covariance) && std::isfinite(v.log_peak) &&
			       std::isfinite(v.log_weight) && std::isfinite(v.alpha) && std::isfinite(v.time_weight) &&
			       std::isfinite(v.direction_weight);
		}
	} // namespace conditioning_detail

	/// Differential of a joint moment query. The primal follows the requested
	/// path. A block lower solve visits the same first and second conditions.
	/// Differentiate C z = u - mu and C K^T = B^T even for a cached preparation.
	template <detail::SupportedCoefficient T, class F, class U>
	requires(std::same_as<U, TimeCondition> || std::same_as<U, ViewCondition<F>> ||
	         std::same_as<U, TimeViewCondition<F>>)
	class ConditionalAD
	{
	public:
		using X = VectorSpace<3, F>;
		using D = ViewCondition<F>;
		using Blocks = probability::GaussianBlocks<X, U, T>;
		using Input = ConditionalVariation<X, U, T>;
		using Output = ConditionalOutputVariation<X, T>;
		using Observation = Element<U, T>;
		using Sample = ConditionalSample<X, T>;
		static constexpr bool has_time = !std::same_as<U, D>, has_view = !std::same_as<U, TimeCondition>;
		static constexpr bool combined = has_time && has_view;

		/// Time and temporal variations use the coordinate units of the model.
		/// The direction is supplied before normalization, with a fixed sign.
		[[nodiscard]] static auto prepare(const Blocks& b, const Observation& raw, T alpha = 1,
		                                  OpacityPolicy<T> profile = {},
		                                  ConditionOrder order = ConditionOrder::joint) noexcept
			-> std::expected<ConditionalAD, NumericError>
		{
			if (!detail::finite(raw))
				return std::unexpected(NumericError::non_finite);
			if ((!combined && order != ConditionOrder::joint) ||
			    (order != ConditionOrder::joint && order != ConditionOrder::time_then_direction &&
			     order != ConditionOrder::direction_then_time))
				return std::unexpected(NumericError::invalid_argument);
			ConditionalAD result;

			result.profile_ = profile;
			auto u = raw;
			std::expected<Sample, NumericError> value = std::unexpected(NumericError::invalid_argument);
			if constexpr (has_view)
			{
				linalg::Vec3<T, F> d;
				for (std::size_t i = 0; i < 3; ++i)
					d[i] = raw[i + has_time];
				auto unit = geometry::UnitDirection<T, F>::make(geometry::Direction<T, F>{d});
				if (!unit)
					return std::unexpected(unit.error());
				result.direction_length_ = linalg::length(d);
				if (!std::isfinite(result.direction_length_))
					return std::unexpected(NumericError::out_of_range);
				result.unit_ = unit->direction().coordinates();
				for (std::size_t i = 0; i < 3; ++i)
					u[i + has_time] = result.unit_[i];
				if constexpr (combined)
				{
					auto model = Gaussian7D<T, F>::from_blocks(b, alpha);
					if (!model)
						return std::unexpected(model.error());
					if (order == ConditionOrder::time_then_direction)
					{
						auto first = model->at_time(raw[0]);
						if (!first)
							return std::unexpected(first.error());
						value = first->evaluate(*unit, profile);
					}
					else if (order == ConditionOrder::direction_then_time)
					{
						auto first = model->at_direction(*unit);
						if (!first)
							return std::unexpected(first.error());
						value = first->evaluate(raw[0], profile);
					}
					else
						value = model->evaluate(raw[0], *unit, profile);
				}
				else
				{
					auto model = Gaussian6D<T, F>::from_blocks(b, alpha);
					if (!model)
						return std::unexpected(model.error());
					value = model->evaluate(*unit, profile);
				}
			}
			else
			{
				auto model = Gaussian4D<T, F>::from_blocks(b, alpha);
				if (!model)
					return std::unexpected(model.error());
				value = model->evaluate(raw[0], profile);
			}
			if (!value)
				return std::unexpected(value.error());
			if (value->rank != 3)
				return std::unexpected(NumericError::degenerate);
			result.sample_ = *value;
			const auto delta = u - b.mean_u;
			auto solve = [&](const auto& permutation) -> std::expected<void, NumericError>
			{
				auto pt = linalg::transpose(permutation);
				auto c = linalg::cholesky(linalg::compose(linalg::compose(permutation, b.uu), pt));
				if (!c)
					return std::unexpected(c.error());
				auto z = c->solve(linalg::apply(permutation, delta));
				if (!z)
					return std::unexpected(z.error());
				auto kt = c->solve(linalg::compose(permutation, linalg::transpose(b.xu)));
				if (!kt)
					return std::unexpected(kt.error());
				result.k_ = linalg::transpose(linalg::compose(pt, *kt));
				result.z_ = linalg::apply(pt, *z);
				return {};
			};
			auto prepare_solve = [&]()
			{
				if constexpr (combined)
				{
					if (order == ConditionOrder::direction_then_time)
						return solve(block_permutation<U, 1, 0>(std::array{T{1}, T{1}}));
				}
				return solve(linalg::identity<U, T>());
			};
			const auto solved = prepare_solve();
			if (!solved)
				return std::unexpected(solved.error());
			if constexpr (combined)
			{
				result.zt_[0] = delta[0] / b.uu(0, 0);
				auto dd = linalg::cholesky(map_block<1, 1>(b.uu));
				if (!dd)
					return std::unexpected(dd.error());
				auto zd = dd->solve(extract<1>(delta));
				if (!zd)
					return std::unexpected(zd.error());
				result.zd_ = inject<1, U>(*zd);
			}
			else if constexpr (has_view)
				result.zd_ = result.z_;
			else
				result.zt_ = result.z_;
			result.lt_ = -T{.5} * linalg::dot(delta, result.zt_);
			result.ld_ = -T{.5} * linalg::dot(delta, result.zd_);
			if (!std::isfinite(result.lt_) || !std::isfinite(result.ld_))
				return std::unexpected(NumericError::out_of_range);
			return result;
		}

		[[nodiscard]] auto sample() const noexcept -> const Sample&
		{
			return sample_;
		}

		[[nodiscard]] auto jvp(const Input& v) const noexcept -> std::expected<Output, NumericError>
		{
			if (!conditioning_detail::finite(v))
				return std::unexpected(NumericError::non_finite);
			const auto& b = v.blocks;
			if (!probability::gaussian_detail::validate_symmetric(b.xx) ||
			    !probability::gaussian_detail::validate_symmetric(b.uu))
				return std::unexpected(NumericError::invalid_argument);
			const auto dr = normalize_variation(v.observation) - b.mean_u;
			const auto dk_rhs = b.xu - linalg::compose(k_, b.uu);
			Output out{};
			out.mean = b.mean_x + linalg::apply(dk_rhs, z_) + linalg::apply(k_, dr);
			out.covariance = conditioning_detail::symmetric(b.xx - linalg::compose(dk_rhs, linalg::transpose(k_)) -
			                                                linalg::compose(k_, linalg::transpose(b.xu)));
			auto log_delta = [&](const auto& z)
			{
				return -linalg::dot(z, dr) + T{.5} * linalg::dot(z, linalg::apply(b.uu, z));
			};
			out.log_peak = log_delta(z_);
			const T dt = log_delta(zt_), dd = log_delta(zd_);
			T time{}, direction{};
			switch (profile_.profile)
			{
				case OpacityProfile::constant:
					break;
				case OpacityProfile::exact:
					if (sample_.order == ConditionOrder::direction_then_time)
					{
						direction = dd;
						time = out.log_peak - dd;
					}
					else
					{
						time = dt;
						direction = out.log_peak - dt;
					}
					break;
				case OpacityProfile::temporal:
					time = dt * profile_.lambda_t + lt_ * v.lambda_t;
					break;
				case OpacityProfile::directional:
					direction = T{2} * (dd * profile_.lambda_opa + ld_ * v.lambda_opa);
					break;
				case OpacityProfile::separate:
					time = dt * profile_.lambda_t + lt_ * v.lambda_t;
					direction = dd * profile_.lambda_d + ld_ * v.lambda_d;
					break;
			}
			out.time_weight = sample_.time_weight * time;
			out.direction_weight = sample_.direction_weight * direction;
			out.log_weight = profile_.profile == OpacityProfile::exact ? out.log_peak : time + direction;
			out.alpha = std::exp(sample_.log_weight) * v.alpha + sample_.alpha * out.log_weight;
			if (!conditioning_detail::finite(out))
				return std::unexpected(NumericError::out_of_range);
			return out;
		}

		[[nodiscard]] auto vjp(const Output& s) const noexcept -> std::expected<Input, NumericError>
		{
			using conditioning_detail::outer_product;
			using conditioning_detail::symmetric;
			if (!conditioning_detail::finite(s))
				return std::unexpected(NumericError::non_finite);
			Input out{};
			out.alpha = std::exp(sample_.log_weight) * s.alpha;
			const auto w = s.log_weight + sample_.alpha * s.alpha;
			const auto st = w + sample_.time_weight * s.time_weight;
			const auto sd = w + sample_.direction_weight * s.direction_weight;
			T peak = s.log_peak, time{}, direction{};
			switch (profile_.profile)
			{
				case OpacityProfile::constant:
					break;
				case OpacityProfile::exact:
					if (sample_.order == ConditionOrder::direction_then_time)
					{
						peak += st;
						direction = sd - st;
					}
					else
					{
						peak += sd;
						time = st - sd;
					}
					break;
				case OpacityProfile::temporal:
					time = st * profile_.lambda_t;
					out.lambda_t = st * lt_;
					break;
				case OpacityProfile::directional:
					direction = T{2} * sd * profile_.lambda_opa;
					out.lambda_opa = T{2} * sd * ld_;
					break;
				case OpacityProfile::separate:
					time = st * profile_.lambda_t;
					out.lambda_t = st * lt_;
					direction = sd * profile_.lambda_d;
					out.lambda_d = sd * ld_;
					break;
			}
			const auto kt = linalg::transpose(k_);
			const auto p = linalg::apply(kt, s.mean);
			const auto delta = p - z_ * peak - zt_ * time - zd_ * direction;
			out.observation = normalize_variation(delta);
			auto& b = out.blocks;
			b.mean_x = s.mean;
			b.mean_u = -delta;
			b.xx = symmetric(s.covariance);
			const auto hk = linalg::compose(b.xx, k_);
			b.xu = outer_product(s.mean, z_) - hk * T{2};
			b.uu = symmetric(
				linalg::compose(kt, hk) - outer_product(p, z_) +
				(outer_product(z_, z_) * peak + outer_product(zt_, zt_) * time + outer_product(zd_, zd_) * direction) *
					T{.5});
			if (!conditioning_detail::finite(out))
				return std::unexpected(NumericError::out_of_range);
			return out;
		}

	private:
		ConditionalAD() = default;
		auto normalize_variation(Observation v) const noexcept -> Observation
		{
			if constexpr (has_view)
			{
				linalg::Vec3<T, F> a;
				for (std::size_t i = 0; i < 3; ++i)
					a[i] = v[i + has_time];
				a = (a - unit_ * linalg::dot(unit_, a)) / direction_length_;
				for (std::size_t i = 0; i < 3; ++i)
					v[i + has_time] = a[i];
			}
			return v;
		}
		Sample sample_{};
		OpacityPolicy<T> profile_{};
		T direction_length_{}, lt_{}, ld_{};
		linalg::Vec3<T, F> unit_{};
		linalg::LinearMap<U, X, T> k_{};
		Observation z_{}, zt_{}, zd_{};
	};

	/// Compose with a factor parameterization without forming an inverse.
	template <class X, class U, class Latent, class T>
	[[nodiscard]] auto joint_factor_jvp(const linalg::LinearMap<Latent, DirectSum<X, U>, T>& factor,
	                                    const linalg::LinearMap<Latent, DirectSum<X, U>, T>& delta) noexcept
	{
		const auto a = linalg::compose(delta, linalg::transpose(factor));
		return probability::GaussianBlocks<X, U, T>::from_joint({}, a + linalg::transpose(a));
	}
	template <class X, class U, class Latent, class T>
	[[nodiscard]] auto joint_factor_vjp(const linalg::LinearMap<Latent, DirectSum<X, U>, T>& factor,
	                                    probability::GaussianBlocks<X, U, T> seed) noexcept
	{
		seed.xu = seed.xu * T{.5};
		const auto g = seed.covariance();
		return linalg::compose(g + linalg::transpose(g), factor);
	}
	/// Local left update Exp(delta) R of a Spin(4) frame and physical scale variation.
	template <detail::SupportedCoefficient T, class F = void>
	class Spin4ShapeAD
	{
	public:
		using Tangent = lie::Tangent<lie::Cover<4>, T, F>;
		using Cotangent = lie::Cotangent<lie::Cover<4>, T, F>;
		using Blocks = typename Gaussian4D<T, F>::Blocks;
		using Joint = typename Blocks::Joint;
		using Matrix = linalg::LinearMap<Joint, Joint, T>;
		struct Pullback
		{
			Cotangent rotation;
			linalg::Vec4<T> scales;
		};

		[[nodiscard]] static auto prepare(const spin::Spin4<T, F>& spin, const linalg::Vec4<T>& scales) noexcept
			-> std::expected<Spin4ShapeAD, NumericError>
		{
			if (!detail::finite(scales))
				return std::unexpected(NumericError::non_finite);
			Spin4ShapeAD result;
			result.rotation_ = spin.matrix();
			for (std::size_t i = 0; i < 4; ++i)
			{
				if (!(scales[i] > 0))
					return std::unexpected(NumericError::invalid_argument);
				for (std::size_t j = 0; j < 4; ++j)
					result.factor_(j, i) = result.rotation_(j, i) * scales[i];
			}
			if (!detail::finite(result.factor_))
				return std::unexpected(NumericError::out_of_range);
			return result;
		}
		[[nodiscard]] auto jvp(const Tangent& turn, const linalg::Vec4<T>& scales = {}) const noexcept
			-> std::expected<Blocks, NumericError>
		{
			Matrix omega;
			omega.coefficients() = lie::hat(turn).coefficients();
			auto change = linalg::compose(omega, factor_);
			for (std::size_t i = 0; i < 4; ++i)
				for (std::size_t j = 0; j < 4; ++j)
					change(i, j) += rotation_(i, j) * scales[j];
			return joint_factor_jvp(factor_, change);
		}
		[[nodiscard]] auto vjp(const Blocks& seed) const noexcept -> std::expected<Pullback, NumericError>
		{
			auto grad = joint_factor_vjp(factor_, seed);
			Pullback out{};
			const auto turn = linalg::compose(grad, linalg::transpose(factor_));
			for (std::size_t k = 0; k < Tangent::size; ++k)
			{
				const auto basis = lie::hat(*Tangent::basis(k));
				for (std::size_t i = 0; i < 4; ++i)
					for (std::size_t j = 0; j < 4; ++j)
						out.rotation[k] += turn(i, j) * basis(i, j);
			}
			for (std::size_t i = 0; i < 4; ++i)
				for (std::size_t j = 0; j < 4; ++j)
					out.scales[j] += grad(i, j) * rotation_(i, j);
			if (!detail::finite(out.scales) || !detail::finite(out.rotation.data))
				return std::unexpected(NumericError::out_of_range);
			return out;
		}

	private:
		Spin4ShapeAD() = default;
		typename spin::Spin4<T, F>::Matrix rotation_;
		Matrix factor_;
	};

	/// Differentiate the original joint shape as well as the supplied refinement.
	/// The discrete diagonal encoding is fixed for the duration of a linearization.
	template <CoordinateSpace X, CoordinateSpace U, detail::SupportedCoefficient T>
	class RefinementAD
	{
	public:
		using Blocks = probability::GaussianBlocks<X, U, T>;
		using Joint = typename Blocks::Joint;
		using Matrix = linalg::LinearMap<Joint, Joint, T>;
		using Residual = Refinement<Joint, T>;
		static constexpr auto n = space_traits<Joint>::dimension;
		struct Pullback
		{
			Blocks original;
			Residual residual;
		};

		[[nodiscard]] static auto prepare(const Blocks& input, const Residual& residual) noexcept
			-> std::expected<RefinementAD, NumericError>
		{
			const auto checked = refine(input, residual);
			if (!checked)
				return std::unexpected(checked.error());
			auto chol = linalg::cholesky(input.covariance());
			if (!chol)
				return std::unexpected(chol.error());
			RefinementAD out;
			out.original_ = chol->lower;
			out.updated_ = out.original_;
			out.mode_ = residual.diagonal;
			for (std::size_t i = 0, k = 0; i < n; ++i)
				for (std::size_t j = 0; j <= i; ++j, ++k)
				{
					if (i == j && out.logarithmic())
						out.updated_(i, j) *= std::exp(residual.lower_delta[k]);
					else
						out.updated_(i, j) += residual.lower_delta[k];
				}
			return out;
		}
		[[nodiscard]] auto jvp(const Blocks& input, const Residual& residual) const noexcept
			-> std::expected<Blocks, NumericError>
		{
			if (residual.diagonal != mode_)
				return std::unexpected(NumericError::invalid_argument);
			const auto covariance = input.covariance();
			auto valid = probability::gaussian_detail::validate_symmetric(covariance);
			if (!valid)
				return std::unexpected(valid.error());
			Matrix dl, df;
			for (std::size_t i = 0, k = 0; i < n; ++i)
				for (std::size_t j = 0; j <= i; ++j, ++k)
				{
					T rhs = covariance(i, j);
					for (std::size_t a = 0; a < j; ++a)
						rhs -= dl(i, a) * original_(j, a) + original_(i, a) * dl(j, a);
					if (i == j)
						dl(i, j) = rhs / (T{2} * original_(i, i));
					else
						dl(i, j) = (rhs - original_(i, j) * dl(j, j)) / original_(j, j);
					df(i, j) = i == j && logarithmic() ?
					               updated_(i, i) * (dl(i, i) / original_(i, i) + residual.lower_delta[k]) :
					               dl(i, j) + residual.lower_delta[k];
				}
			auto d = linalg::compose(df, linalg::transpose(updated_));
			return Blocks::from_joint(input.mean() + residual.mean_delta, d + linalg::transpose(d));
		}
		[[nodiscard]] auto vjp(const Blocks& seed) const noexcept -> std::expected<Pullback, NumericError>
		{
			auto grad = joint_factor_vjp(updated_, seed);
			Residual residual{};
			residual.mean_delta = seed.mean();
			residual.diagonal = mode_;
			Matrix covariance;
			for (std::size_t i = 0, k = 0; i < n; ++i)
				for (std::size_t j = 0; j <= i; ++j, ++k)
				{
					residual.lower_delta[k] = grad(i, j);
					if (i == j && logarithmic())
					{
						residual.lower_delta[k] *= updated_(i, i);
						grad(i, i) *= updated_(i, i) / original_(i, i);
					}
					if (!std::isfinite(residual.lower_delta[k]))
						return std::unexpected(NumericError::out_of_range);
				}
			// Reverse the triangular recurrence. Mirror independent off-diagonals
			// with half weight, then collect both copies of the rectangular block.
			for (std::size_t i = n; i-- > 0;)
				for (std::size_t j = i + 1; j-- > 0;)
				{
					const T g = grad(i, j) / (original_(j, j) * (i == j ? T{2} : T{1}));
					covariance(i, j) = covariance(j, i) = i == j ? g : g / T{2};
					if (i != j)
						grad(j, j) -= g * original_(i, j);
					for (std::size_t k = 0; k < j; ++k)
					{
						grad(i, k) -= g * original_(j, k);
						grad(j, k) -= g * original_(i, k);
					}
				}
			auto result = Blocks::from_joint(seed.mean(), covariance);
			if (!result)
				return std::unexpected(result.error());
			result->xu = result->xu * T{2};
			return Pullback{*result, residual};
		}

	private:
		RefinementAD() = default;
		auto logarithmic() const noexcept -> bool
		{
			return mode_ == DiagonalUpdate::logarithmic;
		}
		Matrix original_, updated_;
		DiagonalUpdate mode_{};
	};
} // namespace almond::math::gs
