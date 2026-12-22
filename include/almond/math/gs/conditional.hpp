#pragma once

#include "almond/math/gs/conditional_spatial.hpp"

namespace almond::math::gs
{
	template <detail::SupportedCoefficient T = float, class F = void>
	class Gaussian7D
	{
	public:
		using X = VectorSpace<3, F>;
		using D = ViewCondition<F>;
		using U = TimeViewCondition<F>;
		using Model = PreparedConditional<X, U, T>;
		using Blocks = typename Model::Blocks;
		using Joint = typename Model::Joint;
		using Sample = ConditionalSample<X, T>;
		using Unit = geometry::UnitDirection<T, F>;

	private:
		/// Original marginals are necessary for the separate opacity rule. Neither
		/// the mean nor the covariance of the second conditional can replace them.
		struct Marginals
		{
			GaussianClock<T> clock;
			Element<U, T> mean;
			T sigma{};
			linalg::Cholesky<D, T> direction;

			auto finish(Sample sample, T alpha, const Element<TimeCondition, T>& t, const Element<D, T>& d,
			            OpacityPolicy<T> profile, ConditionOrder order, T first_log) const noexcept
				-> std::expected<Sample, NumericError>
			{
				const T v = (t[0] - mean[0]) / sigma, tl = -T{0.5} * v * v;
				T dl{};
				if (profile.profile == OpacityProfile::separate || profile.profile == OpacityProfile::directional)
				{
					const auto z = direction.solve_lower(d - extract<1>(mean));
					if (!z)
						return std::unexpected(z.error());
					dl = -T{0.5} * linalg::dot(*z, *z);
				}
				// The direct lower solve visits time first. This fixes how its exact
				// weight is reported as a product, including for correlated conditions.
				if (order == ConditionOrder::joint)
					first_log = tl;
				return conditioning_detail::weight<T>(sample, alpha, profile, tl, dl, order, first_log);
			}
		};

	public:
		struct TimeSlice
		{
			PreparedConditional<X, D, T> spatial;
			Element<TimeCondition, T> time;
			Marginals original;

			[[nodiscard]] auto anchor() const noexcept -> geometry::Point<T, F>
			{
				return geometry::Point<T, F>{spatial.conditioning.mean_x};
			}
			[[nodiscard]] auto evaluate(Unit direction, OpacityPolicy<T> profile = {}) const noexcept
				-> std::expected<Sample, NumericError>
			{
				const auto d = conditioning_detail::coordinates(direction);
				auto sample = spatial.evaluate(d);
				if (!sample)
					return std::unexpected(sample.error());
				return original.finish(*sample, spatial.alpha, time, d, profile, ConditionOrder::time_then_direction,
				                       spatial.prefix_log);
			}
		};
		struct DirectionSlice
		{
			PreparedConditional<X, TimeCondition, T> spatial;
			Element<D, T> direction;
			Marginals original;

			[[nodiscard]] auto evaluate(T seconds, OpacityPolicy<T> profile = {}) const noexcept
				-> std::expected<Sample, NumericError>
			{
				auto t = original.clock.encode(seconds);
				if (!t)
					return std::unexpected(t.error());
				auto sample = spatial.evaluate(*t);
				if (!sample)
					return std::unexpected(sample.error());
				return original.finish(*sample, spatial.alpha, *t, direction, profile,
				                       ConditionOrder::direction_then_time, spatial.prefix_log);
			}
		};

		[[nodiscard]] static auto from_blocks(const Blocks& b, T alpha = 1, std::uint64_t id = 0,
		                                      GaussianClock<T> clock = {}) noexcept
			-> std::expected<Gaussian7D, NumericError>
		{
			return make(Model::from_blocks(b, alpha, id), clock);
		}
		template <CoordinateSpace Latent>
		[[nodiscard]] static auto from_factor(const Element<Joint, T>& mean,
		                                      const linalg::LinearMap<Latent, Joint, T>& factor, T alpha = 1,
		                                      std::uint64_t id = 0, GaussianClock<T> clock = {}) noexcept
			-> std::expected<Gaussian7D, NumericError>
		{
			return make(Model::from_factor(extract<0>(mean), extract<1>(mean), factor, alpha, id), clock);
		}
		[[nodiscard]] auto evaluate(T seconds, Unit direction, OpacityPolicy<T> profile = {}) const noexcept
			-> std::expected<Sample, NumericError>
		{
			const auto t = original_.clock.encode(seconds);
			if (!t)
				return std::unexpected(t.error());
			const auto d = conditioning_detail::coordinates(direction);
			auto sample = model_.evaluate(join<U>(*t, d));
			if (!sample)
				return std::unexpected(sample.error());
			return original_.finish(*sample, model_.alpha, *t, d, profile, ConditionOrder::joint, T{});
		}
		[[nodiscard]] auto at_time(T seconds) const noexcept -> std::expected<TimeSlice, NumericError>
		{
			const auto t = original_.clock.encode(seconds);
			if (!t)
				return std::unexpected(t.error());
			// The first column is the time innovation. Removing it leaves the
			// conditional direction factor and the spatial residual intact.
			const auto& c = model_.conditioning;
			const T z = ((*t)[0] - c.mean_u[0]) / original_.sigma;
			PreparedConditional<X, D, T> partial{{}, model_.alpha, model_.id, -T{.5} * z * z};
			auto& p = partial.conditioning;
			p.mean_x = c.mean_x + linalg::column(c.coupling, 0) * z;
			p.mean_u = extract<1>(c.mean_u) + extract<1>(linalg::column(c.observed.lower, 0)) * z;
			p.observed.lower = map_block<1, 1>(c.observed.lower);
			for (std::size_t j = 0; j < 3; ++j)
				linalg::set_column(p.coupling, j, linalg::column(c.coupling, j + 1));
			p.factor = c.factor;
			p.covariance = c.covariance;
			p.rank = c.rank;
			if (!std::isfinite(partial.prefix_log) || !detail::finite(p.mean_x) || !detail::finite(p.mean_u))
				return std::unexpected(NumericError::out_of_range);
			return TimeSlice{partial, *t, original_};
		}
		[[nodiscard]] auto at_direction(Unit direction) const noexcept -> std::expected<DirectionSlice, NumericError>
		{
			const auto d = conditioning_detail::coordinates(direction);
			const auto& c = model_.conditioning;
			const auto z = original_.direction.solve_lower(d - extract<1>(c.mean_u));
			if (!z)
				return std::unexpected(z.error());
			PreparedConditional<X, TimeCondition, T> partial{{}, model_.alpha, model_.id, -T{.5} * linalg::dot(*z, *z)};
			auto& p = partial.conditioning;
			p.mean_x = c.mean_x + linalg::apply(reverse_.spatial, *z);
			p.mean_u[0] = c.mean_u[0] + linalg::dot(reverse_.temporal, *z);
			p.observed.lower(0, 0) = reverse_.sigma;
			linalg::set_column(p.coupling, 0, reverse_.remaining);
			p.factor = c.factor;
			p.covariance = c.covariance;
			p.rank = c.rank;
			if (!std::isfinite(partial.prefix_log) || !detail::finite(p.mean_x) || !detail::finite(p.mean_u))
				return std::unexpected(NumericError::out_of_range);
			return DirectionSlice{partial, d, original_};
		}
		[[nodiscard]] auto prepared() const noexcept -> const Model&
		{
			return model_;
		}
		template <class To>
		[[nodiscard]] auto reframe(const lie::SO<3, T, F, To>& rotation,
		                           geometry::Displacement<T, To> translation = {}) const noexcept
			-> std::expected<Gaussian7D<T, To>, NumericError>
		{
			using Next = Gaussian7D<T, To>;
			const auto& c = model_.conditioning;
			linalg::LinearMap<D, ViewCondition<To>, T> r;
			r.coefficients() = rotation.matrix().coefficients();
			linalg::LinearMap<U, typename Next::U, T> coordinates;
			coordinates(0, 0) = 1;
			set_map_block<1, 1>(coordinates, r);
			const auto centre = rotation.apply(c.mean_x) + translation.coordinates();
			const auto mean = join<typename Next::Joint>(centre, linalg::apply(coordinates, c.mean_u));
			linalg::LinearMap<Joint, typename Next::Joint, T> factor;
			set_map_block<0, 0>(factor, linalg::compose(rotation.matrix(), c.factor));
			set_map_block<0, 1>(factor, linalg::compose(rotation.matrix(), c.coupling));
			set_map_block<1, 1>(factor, linalg::compose(coordinates, c.observed.lower));
			return Next::from_factor(mean, factor, model_.alpha, model_.id, original_.clock);
		}
		[[nodiscard]] auto clock() const noexcept -> GaussianClock<T>
		{
			return original_.clock;
		}
		[[nodiscard]] auto reclock(GaussianClock<T> clock) const noexcept -> std::expected<Gaussian7D, NumericError>
		{
			auto adjusted = model_;
			auto& c = adjusted.conditioning;
			auto offset = clock.encode(original_.clock.epoch_seconds);
			if (!offset)
				return std::unexpected(offset.error());
			const auto ratio = clock.units_per_second / original_.clock.units_per_second;
			c.mean_u[0] = std::fma(c.mean_u[0], ratio, (*offset)[0]);
			c.observed.lower(0, 0) *= ratio;
			return make(adjusted, clock);
		}

	private:
		Model model_;
		Marginals original_;
		struct DirectionFirst
		{
			linalg::LinearMap<D, X, T> spatial;
			Element<X, T> remaining;
			Element<D, T> temporal;
			T sigma{};
		};
		DirectionFirst reverse_;
		Gaussian7D(Model model, Marginals original, DirectionFirst reverse)
			: model_(model), original_(original), reverse_(reverse)
		{}
		static auto make(std::expected<Model, NumericError> model, GaussianClock<T> clock) noexcept
			-> std::expected<Gaussian7D, NumericError>
		{
			if (!model)
				return std::unexpected(model.error());
			auto valid = clock.encode(clock.epoch_seconds);
			if (!valid)
				return std::unexpected(valid.error());
			const auto& c = model->conditioning;
			const auto sigma = c.observed.lower(0, 0);
			if (!std::isfinite(c.mean_u[0]) || !std::isfinite(sigma) || !(sigma > 0))
				return std::unexpected(NumericError::out_of_range);
			// In (d,t) order only the extra time column lies above the
			// diagonal. Three rotations prepare every subsequent view.
			linalg::Cholesky<D, T> dir{map_block<1, 1>(c.observed.lower)};
			auto h = extract<1>(linalg::column(c.observed.lower, 0));
			DirectionFirst reverse{{}, linalg::column(c.coupling, 0), {}, sigma};
			for (std::size_t i = 0; i < 3; ++i)
			{
				linalg::set_column(reverse.spatial, i, linalg::column(c.coupling, i + 1));
				if (h[i] == 0)
					continue;
				const T r = std::hypot(dir.lower(i, i), h[i]);
				const T cosine = dir.lower(i, i) / r, sine = h[i] / r;
				dir.lower(i, i) = r;
				const auto rotate = [&](T& a, T& b)
				{
					const T x = a;
					a = std::fma(sine, b, cosine * x);
					b = std::fma(-sine, x, cosine * b);
				};
				for (auto k = i + 1; k < 3; ++k)
					rotate(dir.lower(k, i), h[k]);
				for (std::size_t k = 0; k < 3; ++k)
					rotate(reverse.spatial(k, i), reverse.remaining[k]);
				rotate(reverse.temporal[i], reverse.sigma);
			}
			if (!(reverse.sigma > 0) || !detail::finite(dir.lower) || !detail::finite(reverse.spatial) ||
			    !detail::finite(reverse.remaining) || !detail::finite(reverse.temporal))
				return std::unexpected(NumericError::out_of_range);
			return Gaussian7D{*model, Marginals{clock, c.mean_u, sigma, dir}, reverse};
		}
	};
} // namespace almond::math::gs
