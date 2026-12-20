#include "almond/math/batch/skinning.hpp"
#include "batch_actions.hpp"
namespace almond::math::batch::detail
{
	template <typename T>
	auto skin(const Palette<T>& palette, StridedSpan<const Influences<T>> influences, const ReadBuffer<T>& input,
	          const WriteBuffer<T>& output, std::span<LaneStatus> statuses, bool same_frame, bool translate) noexcept
		-> std::expected<void, BatchError>
	{
		if (input.size != influences.size())
			return std::unexpected(BatchError{BatchErrorKind::size_mismatch});
		const std::array extra{palette.memory, address_region(influences)};
		auto checked = validate(input, output, statuses, same_frame, extra);
		if (!checked || input.size == 0)
			return checked;
		for (std::size_t i = 0; i < input.size; ++i)
		{
			const auto& item = influences[i];
			if (std::ranges::any_of(item.indices,
			                        [&](auto index)
			                        {
										return index >= palette.memory.count;
									}))
			{
				statuses[i] = LaneStatus::invalid_index;
				continue;
			}
			const auto data = load_item(input, i);
			if (!valid_values(data))
			{
				statuses[i] = LaneStatus::non_finite;
				continue;
			}
			auto blended = geometry::blending::blend(item.weights,
			                                         [&](std::size_t j) -> const auto&
			                                         {
														 return palette.read(palette.context, item.indices.at(j));
													 });
			if (!blended)
			{
				auto e = blended.error();
				statuses[i] = e == NumericError::zero_length  ? LaneStatus::degenerate :
				              e == NumericError::out_of_range ? LaneStatus::out_of_range :
				                                                LaneStatus::invalid_weight;
				continue;
			}
			auto rigid = geometry::try_rigid<void>(*blended);
			if (!rigid)
			{
				statuses[i] = LaneStatus::out_of_range;
				continue;
			}
			auto x = linalg::rotate(rigid->rotation, linalg::make_vec(data[0], data[1], data[2]));
			if (translate)
				x += rigid->translation.coordinates();
			if (!math::detail::finite(x))
			{
				statuses[i] = LaneStatus::out_of_range;
				continue;
			}
			store_item(output, i, std::array{x[0], x[1], x[2]});
			statuses[i] = LaneStatus::ok;
		}
		return {};
	}
	template auto skin(const Palette<float>&, StridedSpan<const Influences<float>>, const ReadBuffer<float>&,
	                   const WriteBuffer<float>&, std::span<LaneStatus>, bool, bool) noexcept
		-> std::expected<void, BatchError>;
	template auto skin(const Palette<double>&, StridedSpan<const Influences<double>>, const ReadBuffer<double>&,
	                   const WriteBuffer<double>&, std::span<LaneStatus>, bool, bool) noexcept
		-> std::expected<void, BatchError>;
} // namespace almond::math::batch::detail
