#pragma once

#include <span>

#include "almond/math/gs/conditional_model.hpp"
#include "almond/math/lie/group.hpp"
#include "almond/math/linalg/givens.hpp"
#include "almond/math/spin/spin4.hpp"

namespace almond::math::gs
{
	using TimeCondition = VectorSpace<1, struct GaussianTimeTag>;
	template <class F>
	struct ViewConditionTag {};
	template <class F = void>
	using ViewCondition = VectorSpace<3, ViewConditionTag<F>>;
	template <class F = void>
	using TimeViewCondition = DirectSum<TimeCondition, ViewCondition<F>>;

	/// Coordinate stored in the model = (seconds - epoch_seconds) * units_per_second.
	template <detail::SupportedCoefficient T>
	struct GaussianClock
	{
		T epoch_seconds{}, units_per_second{1};
		[[nodiscard]] auto encode(T seconds) const noexcept -> std::expected<Element<TimeCondition, T>, NumericError>
		{
			if (!std::isfinite(seconds) || !std::isfinite(epoch_seconds) || !std::isfinite(units_per_second))
				return std::unexpected(NumericError::non_finite);
			if (!(units_per_second > 0))
				return std::unexpected(NumericError::invalid_argument);
			Element<TimeCondition, T> t{};
			t[0] = (seconds - epoch_seconds) * units_per_second;
			if (!std::isfinite(t[0]))
				return std::unexpected(NumericError::out_of_range);
			return t;
		}
	};

	template <detail::SupportedCoefficient T, class F>
	[[nodiscard]] auto perspective_condition(geometry::Point<T, F> camera, geometry::Point<T, F> anchor,
	                                         ViewSign sign = ViewSign::camera_to_anchor) noexcept
		-> std::expected<geometry::UnitDirection<T, F>, NumericError>
	{
		const auto delta = sign == ViewSign::camera_to_anchor ? anchor - camera : camera - anchor;
		return geometry::UnitDirection<T, F>::make(geometry::Direction<T, F>{delta.coordinates()});
	}

	template <detail::SupportedCoefficient T, class F>
	[[nodiscard]] auto orthographic_condition(geometry::Direction<T, F> parallel_rays,
	                                          ViewSign sign = ViewSign::camera_to_anchor) noexcept
		-> std::expected<geometry::UnitDirection<T, F>, NumericError>
	{
		if (sign == ViewSign::anchor_to_camera)
			parallel_rays = geometry::Direction<T, F>{-parallel_rays.coordinates()};
		return geometry::UnitDirection<T, F>::make(parallel_rays);
	}

	namespace conditioning_detail
	{
		template <class T, class F>
		auto coordinates(geometry::UnitDirection<T, F> direction) noexcept -> Element<ViewCondition<F>, T>
		{
			Element<ViewCondition<F>, T> result;
			result.coefficients() = direction.direction().coordinates().coefficients();
			return result;
		}

		template <class T, class X>
		auto weight(ConditionalSample<X, T> sample, T alpha, OpacityPolicy<T> policy, std::optional<T> time_log,
		            std::optional<T> direction_log, ConditionOrder order, T first_log) noexcept
			-> std::expected<ConditionalSample<X, T>, NumericError>
		{
			T t{}, d{};
			auto positive = [](auto value)
			{
				return std::isfinite(value) && value > 0;
			};
			switch (policy.profile)
			{
				case OpacityProfile::constant:
					break;
				case OpacityProfile::exact:
					if (order == ConditionOrder::direction_then_time)
					{
						d = first_log;
						t = sample.log_peak - d;
					}
					else
					{
						t = first_log;
						d = sample.log_peak - t;
					}
					break;
				case OpacityProfile::temporal:
					if (!time_log || !positive(policy.lambda_t))
						return std::unexpected(NumericError::invalid_argument);
					t = *time_log * policy.lambda_t;
					break;
				case OpacityProfile::directional:
					if (!direction_log || !positive(policy.lambda_opa) || policy.lambda_opa >= 1)
						return std::unexpected(NumericError::invalid_argument);
					d = *direction_log * (T{2} * policy.lambda_opa);
					break;
				case OpacityProfile::separate:
					if (!time_log || !direction_log || !positive(policy.lambda_t) || !positive(policy.lambda_d))
						return std::unexpected(NumericError::invalid_argument);
					t = *time_log * policy.lambda_t;
					d = *direction_log * policy.lambda_d;
					break;
				default:
					return std::unexpected(NumericError::invalid_argument);
			}
			sample.order = order;
			sample.log_weight = policy.profile == OpacityProfile::exact ? sample.log_peak : t + d;
			if (!std::isfinite(sample.log_weight))
				return std::unexpected(NumericError::out_of_range);
			sample.time_weight = std::exp(std::min(T{}, t));
			sample.direction_weight = std::exp(std::min(T{}, d));
			sample.alpha = alpha * std::exp(sample.log_weight);
			return sample;
		}
	} // namespace conditioning_detail

	template <detail::SupportedCoefficient T = float, class F = void>
	class Gaussian4D
	{
	public:
		using X = VectorSpace<3, F>;
		using Model = PreparedConditional<X, TimeCondition, T>;
		using Blocks = typename Model::Blocks;
		using Joint = typename Model::Joint;
		using Rotation = lie::SO<4, T, F>;
		using Plane = linalg::Givens<VectorSpace<4, F>, T>;
		using Sample = ConditionalSample<X, T>;

		[[nodiscard]] static auto from_blocks(const Blocks& b, T alpha = 1, std::uint64_t id = 0,
		                                      GaussianClock<T> clock = {}) noexcept
			-> std::expected<Gaussian4D, NumericError>
		{
			return make(Model::from_blocks(b, alpha, id), clock);
		}
		template <CoordinateSpace Latent>
		[[nodiscard]] static auto from_factor(const Element<Joint, T>& mean,
		                                      const linalg::LinearMap<Latent, Joint, T>& factor, T alpha = 1,
		                                      std::uint64_t id = 0, GaussianClock<T> clock = {}) noexcept
			-> std::expected<Gaussian4D, NumericError>
		{
			return make(Model::from_factor(extract<0>(mean), extract<1>(mean), factor, alpha, id), clock);
		}
		/// XYZT maps to quaternion slots in that order. Pose of the spatial object is separate.
		[[nodiscard]] static auto from_rotation(const Element<Joint, T>& mean, const linalg::Vec4<T>& scales,
		                                        const Rotation& rotation, T alpha = 1, std::uint64_t id = 0,
		                                        GaussianClock<T> clock = {}) noexcept
			-> std::expected<Gaussian4D, NumericError>
		{
			if (!detail::finite(scales))
				return std::unexpected(NumericError::non_finite);
			linalg::LinearMap<Joint, Joint, T> factor;
			for (std::size_t j = 0; j < 4; ++j)
			{
				if (!(scales[j] > 0))
					return std::unexpected(NumericError::invalid_argument);
				for (std::size_t i = 0; i < 4; ++i)
					factor(i, j) = rotation.matrix()(i, j) * scales[j];
			}
			return from_factor(mean, factor, alpha, id, clock);
		}
		[[nodiscard]] static auto from_rotation(const Element<Joint, T>& mean, const linalg::Vec4<T>& scales,
		                                        const spin::Spin4<T, F>& rotation, T alpha = 1, std::uint64_t id = 0,
		                                        GaussianClock<T> clock = {}) noexcept
			-> std::expected<Gaussian4D, NumericError>
		{
			auto r = Rotation::from_matrix(rotation.matrix());
			if (!r)
				return std::unexpected(r.error());
			return from_rotation(mean, scales, *r, alpha, id, clock);
		}
		[[nodiscard]] static auto from_rotation(const Element<Joint, T>& mean, const linalg::Vec4<T>& scales,
		                                        const spin::Even4<T, F>& rotor, T alpha = 1, std::uint64_t id = 0,
		                                        GaussianClock<T> clock = {}) noexcept
			-> std::expected<Gaussian4D, NumericError>
		{
			auto rotation = spin::Spin4<T, F>::from_rotor(rotor);
			if (!rotation)
				return std::unexpected(rotation.error());
			return from_rotation(mean, scales, *rotation, alpha, id, clock);
		}
		[[nodiscard]] static auto from_rotation(const Element<Joint, T>& mean, const linalg::Vec4<T>& scales,
		                                        std::span<const Plane> planes, T alpha = 1, std::uint64_t id = 0,
		                                        GaussianClock<T> clock = {}) noexcept
			-> std::expected<Gaussian4D, NumericError>
		{
			auto r = Rotation::from_matrix(Plane::compose_sequence(planes));
			if (!r)
				return std::unexpected(r.error());
			return from_rotation(mean, scales, *r, alpha, id, clock);
		}
		[[nodiscard]] auto evaluate(T seconds, OpacityPolicy<T> profile = {}) const noexcept
			-> std::expected<Sample, NumericError>
		{
			const auto t = clock_.encode(seconds);
			if (!t)
				return std::unexpected(t.error());
			auto sample = model_.evaluate(*t);
			if (!sample)
				return std::unexpected(sample.error());
			return conditioning_detail::weight<T>(*sample, model_.alpha, profile, sample->log_peak, {},
			                                      ConditionOrder::joint, sample->log_peak);
		}
		[[nodiscard]] auto velocity() const noexcept -> geometry::Velocity<T, F>
		{
			const auto& c = model_.conditioning;
			return geometry::Velocity<T, F>{linalg::column(c.coupling, 0) *
			                                (clock_.units_per_second / c.observed.lower(0, 0))};
		}
		[[nodiscard]] auto prepared() const noexcept -> const Model&
		{
			return model_;
		}
		[[nodiscard]] auto clock() const noexcept -> GaussianClock<T>
		{
			return clock_;
		}
		[[nodiscard]] auto reclock(GaussianClock<T> clock) const noexcept -> std::expected<Gaussian4D, NumericError>
		{
			auto adjusted = model_;
			auto& c = adjusted.conditioning;
			const auto origin = clock.encode(clock_.epoch_seconds);
			if (!origin)
				return std::unexpected(origin.error());
			const auto ratio = clock.units_per_second / clock_.units_per_second;
			c.mean_u[0] = std::fma(c.mean_u[0], ratio, (*origin)[0]);
			c.observed.lower(0, 0) *= ratio;
			return make(adjusted, clock);
		}

	private:
		Gaussian4D(Model model, GaussianClock<T> clock) : model_(model), clock_(clock) {}
		static auto make(std::expected<Model, NumericError> model, GaussianClock<T> clock) noexcept
			-> std::expected<Gaussian4D, NumericError>
		{
			if (!model)
				return std::unexpected(model.error());
			auto valid = clock.encode(clock.epoch_seconds);
			if (!valid)
				return std::unexpected(valid.error());
			auto& c = model->conditioning;
			if (!std::isfinite(c.mean_u[0]) || !std::isfinite(c.observed.lower(0, 0)) || !(c.observed.lower(0, 0) > 0))
				return std::unexpected(NumericError::out_of_range);
			Gaussian4D result{*model, clock};
			if (!detail::finite(result.velocity().coordinates()))
				return std::unexpected(NumericError::out_of_range);
			return result;
		}
		Model model_;
		GaussianClock<T> clock_;
	};

	template <detail::SupportedCoefficient T = float, class F = void>
	class Gaussian6D
	{
	public:
		using X = VectorSpace<3, F>;
		using U = ViewCondition<F>;
		using Model = PreparedConditional<X, U, T>;
		using Blocks = typename Model::Blocks;
		using Joint = typename Model::Joint;
		using Sample = ConditionalSample<X, T>;
		[[nodiscard]] static auto from_blocks(const Blocks& b, T alpha = 1, std::uint64_t id = 0) noexcept
			-> std::expected<Gaussian6D, NumericError>
		{
			auto prepared = Model::from_blocks(b, alpha, id);
			if (!prepared)
				return std::unexpected(prepared.error());
			return Gaussian6D{*prepared};
		}
		template <CoordinateSpace Latent>
		[[nodiscard]] static auto from_factor(const Element<Joint, T>& mean,
		                                      const linalg::LinearMap<Latent, Joint, T>& factor, T alpha = 1,
		                                      std::uint64_t id = 0) noexcept -> std::expected<Gaussian6D, NumericError>
		{
			auto prepared = Model::from_factor(extract<0>(mean), extract<1>(mean), factor, alpha, id);
			if (!prepared)
				return std::unexpected(prepared.error());
			return Gaussian6D{*prepared};
		}
		[[nodiscard]] auto evaluate(geometry::UnitDirection<T, F> direction,
		                            OpacityPolicy<T> profile = {}) const noexcept -> std::expected<Sample, NumericError>
		{
			auto sample = model_.evaluate(conditioning_detail::coordinates(direction));
			if (!sample)
				return std::unexpected(sample.error());
			return conditioning_detail::weight<T>(*sample, model_.alpha, profile, {}, sample->log_peak,
			                                      ConditionOrder::joint, T{});
		}
		[[nodiscard]] auto anchor() const noexcept -> geometry::Point<T, F>
		{
			return geometry::Point<T, F>{model_.conditioning.mean_x};
		}
		template <class To>
		[[nodiscard]] auto reframe(const lie::SO<3, T, F, To>& rotation,
		                           geometry::Displacement<T, To> translation = {}) const noexcept
			-> std::expected<Gaussian6D<T, To>, NumericError>
		{
			using Next = Gaussian6D<T, To>;
			const auto& c = model_.conditioning;
			linalg::LinearMap<U, ViewCondition<To>, T> r;
			r.coefficients() = rotation.matrix().coefficients();
			const auto centre = rotation.apply(c.mean_x) + translation.coordinates();
			const auto mean = join<typename Next::Joint>(centre, linalg::apply(r, c.mean_u));
			linalg::LinearMap<Joint, typename Next::Joint, T> factor;
			set_map_block<0, 0>(factor, linalg::compose(rotation.matrix(), c.factor));
			set_map_block<0, 1>(factor, linalg::compose(rotation.matrix(), c.coupling));
			set_map_block<1, 1>(factor, linalg::compose(r, c.observed.lower));
			return Next::from_factor(mean, factor, model_.alpha, model_.id);
		}
		[[nodiscard]] auto prepared() const noexcept -> const Model&
		{
			return model_;
		}

	private:
		explicit Gaussian6D(Model model) : model_(model) {}
		Model model_;
	};
} // namespace almond::math::gs
