#include <bit>
#include <limits>

#include "almond/math/gpu.hpp"
#include "runtime_cases.hpp"

namespace almond::math::tests
{
	namespace
	{
		using namespace gpu;
		using enum Layout;
		static_assert(Format{std140, 1}.stride() == 16 && Format{std140, 2}.stride() == 16 &&
		              Format{std140, 3}.stride() == 16);
		static_assert(Format{std430, 1}.stride() == 4 && Format{std430, 2}.stride() == 8 &&
		              Format{std430, 3}.stride() == 16);
		static_assert(Format{std140, 3, 3}.stride() == 48 && Format{std430, 3, 3}.stride() == 48);
		static_assert(sizeof(linalg::LinearMap<VectorSpace<3>, VectorSpace<3>, float>) == 36);
		auto round_trip(Format f) -> bool
		{
			std::array<float, 32> a{}, b{};
			b.fill(-9);
			auto src = *TensorView<float, 3>::make(std::span{a}, {2, 3, 2}, {5, 1, 16});
			auto dst = *TensorView<float, 3>::make(std::span{b}, {2, 3, 2}, {1, 4, 16});
			std::array<std::byte, 128> bytes{};
			bytes.fill(std::byte{0xcd});
			auto expected = bytes;
			for (unsigned i = 0; i < 2; ++i)
				for (unsigned r = 0; r < 2; ++r)
					for (unsigned c = 0; c < 3; ++c)
					{
						const auto value = static_cast<float>(1 + 3 * r + c + 6 * i);
						src.at({r, c, i}) = value;
						const unsigned offset =
							f.major == Major::row ? 16 * r + 4 * c : (f.layout == std140 ? 16 : 8) * c + 4 * r;
						std::memcpy(&expected.at(4 + 64 * i + offset), &value, 4);
					}
			const Region region{f, 4, 64};
			if (!pack(bytes, region, src) || bytes != expected || !unpack(dst, region, bytes))
				return false;
			for (unsigned i = 0; i < 2; ++i)
				for (unsigned r = 0; r < 2; ++r)
					for (unsigned c = 0; c < 3; ++c)
						if (dst.at({r, c, i}) != src.at({r, c, i}))
							return false;
			if (b.at(2) != -9 || b.at(31) != -9)
				return false;
			const auto saved = bytes;
			if (pack(std::span{bytes}.first(70), region, src) || pack(bytes, {f, 0, 8}, src) ||
			    pack(bytes, {f, 0, std::numeric_limits<std::size_t>::max()}, src) ||
			    pack(bytes, {{std430, 2, 2}}, src) || saved != bytes)
				return false;
			auto matrix = *MatrixView<float>::make(std::span{a}, 2, 3, 5, 1);
			if (direct(matrix, f) || pack(std::as_writable_bytes(std::span{a}), region, matrix) ||
			    !pack(bytes, region, matrix))
				return false;
			std::array<linalg::LinearMap<VectorSpace<3>, VectorSpace<2>, float>, 2> owners{};
			if (!unpack(std::span{owners}, region, bytes) || owners[1](1, 2) != 12.f)
				return false;
			bytes.fill(std::byte{0xcd});
			return pack(bytes, region, std::span{owners}) && expected == bytes;
		}
	} // namespace
	auto gpu_layout() -> bool
	{
		for (auto layout : {std140, std430})
			for (auto major : {Major::row, Major::column})
				if (!round_trip({layout, 2, 3, major}))
					return false;
		const auto node = record(std430, {Format{std430, 3}.field(), Format{}.field(), Format{}.field(Scalar::uint)});
		const auto nested = record(std430, {gpu::array(node, std430, 2)});
		for (auto layout : {std140, std430})
		{
			const auto inner = record(layout, {Format{layout, 3}.field()});
			const auto outer = record(layout, {inner, Format{layout}.field()});
			if (inner.size != 12 || outer.members[1].offset != 16 || outer.size != 20)
				return false;
		}
		if (node.members[1].offset != 12 || node.members[2].offset != 16 || nested.members[0].array_stride != 32 ||
		    nested.size != 64)
			return false;
		Instances instances{};
		instances.records[1].enabled = true;
		if (std::bit_cast<std::array<std::uint32_t, 16>>(instances)[12] != 1)
			return false;
		auto empty = StridedSpan<float>::make(std::span<float>{}, 0);
		if (!pack({}, {{}}, *empty))
			return false;
		alignas(16) std::array<float, 8> v{1, 0, 2, 0, 3};
		auto strided = StridedSpan<float>::make(std::span{v}, 3, 2);
		std::array<std::byte, 48> out{};
		if (!pack(out, {{std140}}, *strided) || std::bit_cast<std::array<float, 12>>(out)[8] != 3.f)
			return false;
		if (!direct(*MatrixView<float>::make(std::span{v}, 2, 3, 1, 2), {std430, 2, 3}) ||
		    direct(*MatrixView<float>::make(std::span{v}.subspan(1), 2, 3, 1, 2), {std430, 2, 3}))
			return false;
		geometry::Affine<> a{};
		a.translation = geometry::Displacement<>{linalg::make_vec(10.f, 11.f, 12.f)};
		for (unsigned r = 0; r < 3; ++r)
			for (unsigned c = 0; c < 3; ++c)
				a.linear(r, c) = static_cast<float>(1 + r * 3 + c);
		const auto first = affine_rows(a);
		a.linear(0, 0) = -1;
		a.translation = geometry::Displacement<>{linalg::make_vec(13.f, 14.f, 15.f)};
		if (std::bit_cast<std::array<float, 24>>(std::array{first, affine_rows(a)}) !=
		    std::array<float, 24>{1, 2, 3, 10, 4, 5, 6, 11, 7, 8, 9, 12, -1, 2, 3, 13, 4, 5, 6, 14, 7, 8, 9, 15})
			return false;
		using enum interop::QuaternionOrder;
		const linalg::Quat<float> q{1, 2, 3, 4};
		const auto w = quaternion(q, wxyz), x = quaternion(q, xyzw);
		auto r = rotation(w, wxyz), s = rotation(x, xyzw);
		return w == Float4{1, 2, 3, 4} && x == Float4{2, 3, 4, 1} && r && s &&
		       quaternion(r->raw(), wxyz) == quaternion(s->raw(), wxyz) && !rotation({}, wxyz) &&
		       !rotation({1, 0, 0, std::numeric_limits<float>::infinity()}, xyzw);
	}
} // namespace almond::math::tests
