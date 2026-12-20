#pragma once
#include "almond/math/batch.hpp"
#include "almond/math/geometry/projection.hpp"
#include "almond/math/lie/similarity.hpp"
#include "almond/math/linalg/givens.hpp"

namespace almond::math::batch
{
	enum class LaneStatus : std::uint32_t
	{
		ok,
		invalid_index,
		invalid_weight,
		non_finite,
		degenerate,
		out_of_range
	};
	namespace detail
	{
		template <typename T, std::size_t N>
		struct Action
		{
			std::array<T, N * N> linear{};
			std::array<T, N> offset{};
		};
		template <typename T, std::size_t N>
		auto apply_action(const Action<T, N>& action, const ReadBuffer<T, N>& input, const WriteBuffer<T, N>& output,
		                  std::span<LaneStatus> statuses, bool same_frame) noexcept -> std::expected<void, BatchError>;
	} // namespace detail
	template <typename T, typename A, typename B, std::size_t N>
	requires(N == 3 || N == 4)
	class PreparedAction
	{
	public:
		explicit PreparedAction(const linalg::LinearMap<VectorSpace<N, A>, VectorSpace<N, B>, T>& m,
		                        const linalg::Vec<T, N, B>& offset = {}) noexcept
		{
			for (std::size_t i = 0; i < N; ++i)
			{
				data_.offset.at(i) = offset.at({i});
				for (std::size_t j = 0; j < N; ++j)
					data_.linear.at(i * N + j) = m(i, j);
			}
		}
		template <geometry::SpatialRole Role>
		requires(Role != geometry::SpatialRole::normal)
		[[nodiscard]] auto apply(const geometry::SpatialSetView<const T, A, Role, N>& input,
		                         const geometry::SpatialSetView<T, B, Role, N>& output,
		                         std::span<LaneStatus> status) const noexcept
		{
			auto action = data_;
			if constexpr (Role != geometry::SpatialRole::point)
				action.offset = {};
			return detail::apply_action(action, detail::prepare_input(input), detail::prepare_output(output), status,
			                            std::same_as<A, B>);
		}

	private:
		detail::Action<T, N> data_;
	};
	template <typename T, typename A, std::size_t N>
	[[nodiscard]] auto prepare(const geometry::Projector<VectorSpace<N, A>, T>& p)
	{
		return PreparedAction<T, A, A, N>{p.matrix()};
	}
	template <typename T, typename A, std::size_t N, std::size_t K>
	[[nodiscard]] auto prepare(std::span<const linalg::Givens<VectorSpace<N, A>, T>, K> steps)
	{
		return PreparedAction<T, A, A, N>{linalg::Givens<VectorSpace<N, A>, T>::compose_sequence(steps)};
	}
	template <typename T, typename A, typename B>
	[[nodiscard]] auto prepare(const spin::Spin4<T, A, B>& spin)
	{
		return PreparedAction<T, A, B, 4>{spin.matrix()};
	}
	template <typename T, typename A, typename B, typename F>
	requires(std::same_as<F, lie::Motion<3>> || std::same_as<F, lie::Similarity<3>>)
	[[nodiscard]] auto prepare(const lie::Group<F, T, A, B>& pose)
	{
		return PreparedAction<T, A, B, 3>{pose.linear(), pose.translation()};
	}
} // namespace almond::math::batch
