#include "batch_actions.hpp"
namespace almond::math::batch::detail
{
	template <typename T, std::size_t N>
	auto apply_action(const Action<T, N>& action, const ReadBuffer<T, N>& input, const WriteBuffer<T, N>& output,
	                  std::span<LaneStatus> statuses, bool same_frame) noexcept -> std::expected<void, BatchError>
	{
		auto checked = validate(input, output, statuses, same_frame);
		if (!checked || !input.size)
			return checked;
		if (!valid_values(action.linear) || !valid_values(action.offset))
			return std::unexpected(BatchError{BatchErrorKind::numeric, NumericError::non_finite});
		for (std::size_t i = 0; i < input.size; ++i)
		{
			const auto x = load_item(input, i);
			auto y = action.offset;
			for (std::size_t j = 0; j < N; ++j)
				for (std::size_t k = 0; k < N; ++k)
					y.at(j) += action.linear.at(j * N + k) * x.at(k);
			const auto result = valid_values(y) ? LaneStatus::ok :
			                    valid_values(x) ? LaneStatus::out_of_range :
			                                      LaneStatus::non_finite;
			statuses[i] = result;
			if (result == LaneStatus::ok)
				store_item(output, i, y);
		}
		return {};
	}
	template auto apply_action(const Action<float, 3>&, const ReadBuffer<float, 3>&, const WriteBuffer<float, 3>&,
	                           std::span<LaneStatus>, bool) noexcept -> std::expected<void, BatchError>;
	template auto apply_action(const Action<float, 4>&, const ReadBuffer<float, 4>&, const WriteBuffer<float, 4>&,
	                           std::span<LaneStatus>, bool) noexcept -> std::expected<void, BatchError>;
	template auto apply_action(const Action<double, 3>&, const ReadBuffer<double, 3>&, const WriteBuffer<double, 3>&,
	                           std::span<LaneStatus>, bool) noexcept -> std::expected<void, BatchError>;
	template auto apply_action(const Action<double, 4>&, const ReadBuffer<double, 4>&, const WriteBuffer<double, 4>&,
	                           std::span<LaneStatus>, bool) noexcept -> std::expected<void, BatchError>;
} // namespace almond::math::batch::detail
