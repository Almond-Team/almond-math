#pragma once

#include <cstdint>

#include "almond/math/gs/geometry.hpp"
#include "almond/math/probability/gaussian_conditioning.hpp"

namespace almond::math::gs
{
	enum class ConditionOrder
	{
		joint,
		time_then_direction,
		direction_then_time
	};
	enum class OpacityProfile
	{
		constant,
		exact,
		temporal,
		directional,
		separate
	};

	template <detail::SupportedCoefficient T>
	struct OpacityPolicy
	{
		OpacityProfile profile = OpacityProfile::exact;
		T lambda_t{1}, lambda_d{1}, lambda_opa{T{0.5}};
	};

	/// log_peak is always the exact joint slice. log_weight reflects the selected
	/// opacity rule. For exact ordered slices the two weights follow that order.
	template <CoordinateSpace X, detail::SupportedCoefficient T>
	struct ConditionalSample : probability::GaussianSlice<X, T>
	{
		std::uint64_t id{};
		T alpha{}, log_weight{}, time_weight{1}, direction_weight{1};
		ConditionOrder order = ConditionOrder::joint;
	};

	template <detail::SupportedCoefficient T, class F>
	[[nodiscard]] auto conditional_geometry(const ConditionalSample<VectorSpace<3, F>, T>& sample) noexcept
		-> Geometry<T, F>
	{
		return {geometry::Point<T, F>{sample.mean}, sample.factor};
	}

	namespace conditioning_detail
	{
		template <detail::SupportedCoefficient T>
		auto valid_alpha(T alpha) noexcept -> std::expected<void, NumericError>
		{
			if (!std::isfinite(alpha))
				return std::unexpected(NumericError::non_finite);
			if (alpha < 0 || alpha > 1)
				return std::unexpected(NumericError::invalid_argument);
			return {};
		}

		template <std::size_t Index, SumSpace U>
		struct Remainder
		{
			static constexpr auto count = std::tuple_size_v<typename sum_detail::Traits<U>::Types>;
			static_assert(Index < count && count >= 2);
			template <std::size_t... I>
			static auto type(std::index_sequence<I...>)
				-> std::conditional_t<count == 2, Summand<Index == 0 ? 1 : 0, U>,
				                      DirectSum<Summand<(I < Index ? I : I + 1), U>...>>;
			using Space = decltype(type(std::make_index_sequence<count - 1>{}));
			static constexpr auto start = sum_detail::Traits<U>::offsets[Index];
			static constexpr auto length = space_traits<Summand<Index, U>>::dimension;
		};
	} // namespace conditioning_detail

	template <CoordinateSpace X, CoordinateSpace U, detail::SupportedCoefficient T = float>
	struct PreparedConditional
	{
		using Blocks = probability::GaussianBlocks<X, U, T>;
		using Joint = typename Blocks::Joint;
		probability::PreparedConditioning<X, U, T> conditioning;
		T alpha{1};
		std::uint64_t id{};
		T prefix_log{};

		[[nodiscard]] static auto from_blocks(const Blocks& blocks, T alpha = T{1}, std::uint64_t id = 0,
		                                      linalg::RankTolerance<T> tolerance = {}) noexcept
			-> std::expected<PreparedConditional, NumericError>
		{
			const auto valid = conditioning_detail::valid_alpha(alpha);
			if (!valid)
				return std::unexpected(valid.error());
			auto value = probability::prepare_conditioning(blocks, tolerance);
			if (!value)
				return std::unexpected(value.error());
			return PreparedConditional{*value, alpha, id};
		}

		template <CoordinateSpace Latent>
		[[nodiscard]] static auto from_factor(const Element<X, T>& mean_x, const Element<U, T>& mean_u,
		                                      const linalg::LinearMap<Latent, Joint, T>& factor, T alpha = T{1},
		                                      std::uint64_t id = 0, linalg::RankTolerance<T> tolerance = {}) noexcept
			-> std::expected<PreparedConditional, NumericError>
		{
			const auto valid = conditioning_detail::valid_alpha(alpha);
			if (!valid)
				return std::unexpected(valid.error());
			auto value = probability::prepare_conditioning(mean_x, mean_u, factor, tolerance);
			if (!value)
				return std::unexpected(value.error());
			return PreparedConditional{*value, alpha, id};
		}

		[[nodiscard]] auto evaluate(const Element<U, T>& u) const noexcept
			-> std::expected<ConditionalSample<X, T>, NumericError>
		{
			auto slice = conditioning.evaluate(u);
			if (!slice)
				return std::unexpected(slice.error());
			slice->log_peak += prefix_log;
			if (!std::isfinite(slice->log_peak))
				return std::unexpected(NumericError::out_of_range);
			return ConditionalSample<X, T>{*slice, id, alpha * std::exp(slice->log_peak), slice->log_peak};
		}

		/// Fix one role and retain the conditional joint law of X and every other
		/// role, in their original order. Work from the factor to avoid a downdate.
		template <std::size_t I, class Conditions = U>
		requires(SumSpace<Conditions> && std::same_as<Conditions, U>)
		[[nodiscard]] auto partial(const Element<Summand<I, Conditions>, T>& fixed) const noexcept
			-> std::expected<PreparedConditional<X, typename conditioning_detail::Remainder<I, Conditions>::Space, T>,
			                 NumericError>
		{
			using Group = conditioning_detail::Remainder<I, Conditions>;
			using Remaining = typename Group::Space;
			using Selected = Summand<I, Conditions>;
			using Rest = DirectSum<X, Remaining>;
			using Reordered = DirectSum<Rest, Selected>;
			constexpr auto nx = space_traits<X>::dimension, nu = space_traits<U>::dimension;
			constexpr auto nr = space_traits<Remaining>::dimension;
			const auto& c = conditioning;
			Element<Remaining, T> mean;
			linalg::LinearMap<Joint, Reordered, T> factor;
			for (std::size_t i = 0; i < nx; ++i)
			{
				for (std::size_t j = 0; j < nx; ++j)
					factor(i, j) = c.factor(i, j);
				for (std::size_t j = 0; j < nu; ++j)
					factor(i, nx + j) = c.coupling(i, j);
			}
			for (std::size_t i = 0; i < nu; ++i)
			{
				const bool selected = i >= Group::start && i < Group::start + Group::length;
				const auto offset = selected ? nr + (i - Group::start) : (i < Group::start ? i : i - Group::length);
				if (!selected)
					detail::coordinate(mean, offset) = c.mean_u[i];
				for (std::size_t j = 0; j < nu; ++j)
					factor(nx + offset, nx + j) = c.observed.lower(i, j);
			}
			auto stage = probability::condition(join<Rest>(c.mean_x, mean), extract<I>(c.mean_u), factor, fixed);
			if (!stage)
				return std::unexpected(stage.error());
			auto next = PreparedConditional<X, Remaining, T>::from_factor(
				extract<0>(stage->mean), extract<1>(stage->mean), stage->factor, alpha, id);
			if (!next)
				return std::unexpected(next.error());
			next->prefix_log = prefix_log + stage->log_peak;
			if (!std::isfinite(next->prefix_log))
				return std::unexpected(NumericError::out_of_range);
			return next;
		}
	};

	template <CoordinateSpace X, CoordinateSpace U, detail::SupportedCoefficient T = float>
	struct ConditionalGaussian
	{
		using Blocks = probability::GaussianBlocks<X, U, T>;
		Blocks blocks;
		T alpha{1};
		std::uint64_t id{};

		[[nodiscard]] static auto from_blocks(const Blocks& data, T opacity = T{1}, std::uint64_t source = 0) noexcept
			-> std::expected<ConditionalGaussian, NumericError>
		{
			ConditionalGaussian raw{data, opacity, source};
			auto valid = raw.prepare();
			if (!valid)
				return std::unexpected(valid.error());
			return raw;
		}
		[[nodiscard]] auto prepare(linalg::RankTolerance<T> tolerance = {}) const noexcept
		{
			return PreparedConditional<X, U, T>::from_blocks(blocks, alpha, id, tolerance);
		}
		[[nodiscard]] auto evaluate(const Element<U, T>& u) const noexcept
			-> std::expected<ConditionalSample<X, T>, NumericError>
		{
			auto prepared = prepare();
			if (!prepared)
				return std::unexpected(prepared.error());
			return prepared->evaluate(u);
		}
	};
} // namespace almond::math::gs
