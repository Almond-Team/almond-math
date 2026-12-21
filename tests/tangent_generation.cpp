#include "almond/math/geometry/spatial_queries.hpp"
#include "cases/mikk_reference.hpp"
#include "tangent_cases.hpp"

namespace almond::math::tests
{
	namespace
	{
		using namespace geometry;
		auto matches(const mikk::Square& mesh, bool mirrored) -> bool
		{
			const auto input = mesh.prepare();
			if (!input)
				return false;
			std::array<FullTangent<>, 6> full{};
			std::array<CompactTangent<>, 6> basic{};
			std::array<tangents::Result, 6> raw{};
			if (!mikk::Reference{input->corners(), raw}.run() || !generate_tangents(*input, std::span{full}) ||
			    !generate_tangents(*input, std::span{basic}))
				return false;
			for (std::size_t i = 0; i < 6; ++i)
			{
				const auto& item = full[i];
				const auto& ref = raw[i];
				if (item.source != TangentSource::generated || item.compact.sign != ref.sign ||
				    basic[i].sign != ref.sign || item.scale_s != ref.scale_s || item.scale_t != ref.scale_t)
					return false;
				for (std::size_t k = 0; k < 3; ++k)
					if (item.compact.tangent.coordinates()[k] != ref.tangent[k] ||
					    basic[i].tangent.coordinates()[k] != ref.tangent[k] ||
					    item.bitangent.coordinates()[k] != ref.bitangent[k])
						return false;
				if (mirrored)
				{
					Affine<> reflect;
					reflect.linear(0, 0) = -1;
					reflect.linear(1, 1) = reflect.linear(2, 2) = 1;
					const auto frame = tangent_frame(reflect, mesh.normals[i], basic[i].tangent, basic[i].sign);
					if (!frame || frame->sign != -ref.sign || frame->bitangent[0] != -ref.bitangent[0] ||
					    frame->bitangent[1] != ref.bitangent[1] || frame->bitangent[2] != ref.bitangent[2])
						return false;
				}
			}
			return (basic[0].sign != basic[3].sign) == mirrored;
		}

		auto degeneracies() -> bool
		{
			mikk::Square square;
			std::array<FullTangent<>, 6> full{};
			for (auto& item : full)
				item.scale_s = 42;
			square.uv[5] = square.uv[4];
			auto input = *square.prepare();
			if (generate_tangents(input, std::span{full}.first<5>()) !=
			        std::unexpected(TangentError::insufficient_output) ||
			    generate_tangents(input, std::span{full}) != std::unexpected(TangentError::degenerate_uv) ||
			    !std::ranges::all_of(full,
			                         [](const auto& v)
			                         {
										 return v.scale_s == 42;
									 }))
				return false;
			std::array<CompactTangent<>, 6> compact{};
			if (generate_tangents(input, std::span{compact}, DegenerateTangent::report) !=
			        std::unexpected(TangentError::invalid_frame) ||
			    compact[0].sign != 0 || !generate_tangents(input, std::span{full}, DegenerateTangent::report) ||
			    !full[3].collapsed_uv || full[3].collapsed_position || full[3].source != TangentSource::inherited ||
			    full[5].source != TangentSource::undefined || full[3].compact.sign != full[0].compact.sign)
				return false;
			square = mikk::Square{};
			square.ids[5] = square.ids[4];
			input = *square.prepare();
			if (generate_tangents(input, std::span{full}) != std::unexpected(TangentError::degenerate_position) ||
			    !generate_tangents(input, std::span{full}, DegenerateTangent::report) || !full[3].collapsed_position ||
			    full[3].collapsed_uv || full[5].source != TangentSource::undefined)
				return false;
			square.ids.fill(0);
			square.uv.fill({});
			return generate_tangents(*square.prepare(), std::span{full}, DegenerateTangent::report) &&
			       std::ranges::all_of(full,
			                           [](const auto& v)
			                           {
										   return v.collapsed_position && v.collapsed_uv &&
										          v.source == TangentSource::undefined;
									   });
		}
	} // namespace
	auto tangent_generation() -> bool
	{
		mikk::Square square;
		if (!matches(square, false))
			return false;
		square.uv[5] = square.uv[1];
		if (!matches(square, true))
			return false;
		for (std::size_t i = 0; i < 3; ++i)
		{
			std::swap(square.ids[i], square.ids[i + 3]);
			std::swap(square.uv[i], square.uv[i + 3]);
		}
		if (!matches(square, true))
			return false;
		square = mikk::Square{};
		square.z[3] = 1;
		for (std::size_t i = 3; i < 6; ++i)
			square.normals[i] = mikk::Square::N{linalg::make_vec(1.f, -1.f, 1.f)};
		square.uv[5] = linalg::make_vec(-0.25f, 2.f);
		return matches(square, false) && degeneracies();
	}
} // namespace almond::math::tests
