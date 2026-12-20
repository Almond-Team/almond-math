#include "algebra_data.hpp"
#include "almond/math/interop/spirv/inspect.hpp"
#include "check.hpp"

namespace gpu_tests
{
	namespace
	{
		using namespace almond::math::gpu;
		using namespace almond::math::interop::spirv;
		using enum Layout;
		const Query input{Stage::compute, "main", 0, 0, Resource::storage, Convention::slang};
		auto checked(const Words& code, const Query& q) -> Inspection
		{
			auto result = inspect(code, q);
			require(result.has_value(), result ? "" : result.error().detail);
			return *result;
		}
		void matches(const Block& block, const Inspection& actual)
		{
			for (auto& d : compare(block, actual))
				require(false, d.path + " " + d.property + " " + d.expected + " != " + d.actual);
		}
		void mismatch(const Block& expected, const Inspection& actual, std::string path, std::string property,
		              std::string wanted, std::string found)
		{
			const auto errors = compare(expected, actual);
			require(std::ranges::any_of(errors,
			                            [&](auto& d)
			                            {
											return d.path.ends_with(path) && d.property == property &&
											       d.expected == wanted && d.actual == found;
										}),
			        path + " " + property);
		}
		auto rewrite(const Words& code, bool specialize = false, bool collide = false) -> Words
		{
			// Validated fixtures only. Omit OpName/OpMemberName, optionally change Binding or OpConstant.
			Words result(code.begin(), code.begin() + 5);
			for (std::size_t i = 5; i < code.size();)
			{
				const auto n = code[i] >> 16, op = code[i] & 0xffff;
				require(n && n <= code.size() - i);
				if (op != 5 && op != 6)
				{
					const auto offset = result.size();
					result.insert(result.end(), code.data() + i, code.data() + i + n);
					if (collide && op == 71 && n == 4 && code[i + 2] == 33)
						result.back() = 0;
					if (specialize && op == 43 && n == 4 && code[i + 3] == 1000)
						result[offset] = (n << 16) | 50;
				}
				i += n;
			}
			return result;
		}
		void matrices(const Path& path, Major major)
		{
			const auto algebra_layout = checked(read(path / "algebra.spv"), input);
			const auto& data = algebra_layout.logical.record;
			require(required_bytes(data, 0, 0) == 0 && required_bytes(data, 1, 512) == 512 &&
			        !required_bytes(data, 1, 511));
			matches({Resource::storage, std430, record(std430, {array(algebra::schema(), std430)})}, algebra_layout);
			const auto code = read(path / "matrix.spv");
			const auto m = checked(code, input);
			const Format f{std430, 2, 3, major};
			Block block{Resource::storage, std430, record(std430, {array(f.field(), std430)})};
			matches(block, m);
			require(m.raw.record.members[0].major != major && m.raw.record.members[0].columns == 2);
			require(required_bytes(m.logical.record, 2, 2 * f.stride()) == 2 * f.stride() &&
			        !required_bytes(m.logical.record, 2, 2 * f.stride() - 1));
			block.record.members[0].matrix_stride = 12;
			mismatch(block, m, "binding0[0]", "MatrixStride", "12", major == Major::column ? "8" : "16");
			auto unknown = input;
			unknown.convention = Convention::unknown;
			mismatch(block, checked(code, unknown), "binding0[0]", "Convention", "specified", "unknown");
			const Query scene{Stage::compute, "main", 1, 2, Resource::uniform, Convention::slang};
			const auto layout = read(path / "layout.spv");
			const auto reflected = checked(layout, scene);
			auto schema = [&](std::size_t count)
			{
				const auto node =
					record(std140, {Format{std140, 3}.field(), Format{}.field(), Format{}.field(Scalar::uint)});
				return Block{Resource::uniform, std140,
				             record(std140, {Format{std140, 4}.field(), record(std140, {array(node, std140, count)}),
				                             Format{std140, 2, 3, major}.field()})};
			};
			auto expected = schema(1000);
			matches(expected, reflected);
			auto large = schema(1024);
			mismatch(large, reflected, "binding2[1][0]", "Count", "1024", "1000");
			mismatch(large, reflected, "binding2", "Size", std::to_string(large.record.size),
			         std::to_string(expected.record.size));
			auto reversed = reflected;
			reversed.logical = large;
			mismatch(expected, reversed, "binding2[1][0]", "Count", "1000", "1024");
			auto& nodes = expected.record.members[1].members[0];
			nodes.array_stride = 48;
			mismatch(expected, reflected, "[1][0]", "ArrayStride", "48", "32");
			nodes.array_stride = 32;
			auto& flag = nodes.members[2];
			flag.offset = 20;
			mismatch(expected, reflected, "[1][0][2]", "Offset", "20", "16");
			flag.offset = 16;
			flag.scalar = Scalar::sint;
			mismatch(expected, reflected, "[1][0][2]", "Scalar", "2", "3");
			flag.scalar = Scalar::uint;
			flag.bits = 16;
			mismatch(expected, reflected, "[1][0][2]", "Width", "16", "32");
			const auto special = checked(rewrite(layout, true), scene);
			require(required_bytes(special.logical.record, 1, 100000).error() == Error::unresolved);
		}
	} // namespace
	void spirv_cases(const Path& root)
	{
		for (auto kind : {"source", "ir"})
		{
			auto path = root / "precise-column" / kind;
			auto code = read(path / "copy.spv");
			auto stripped = rewrite(code);
			auto first = checked(stripped, input);
			auto other = input;
			other.binding = 1;
			matches(first.logical, checked(stripped, other));
			other.binding = 2;
			require(inspect(code, other).error().code == Error::missing);
			other = input;
			other.entry = "absent";
			require(inspect(code, other).error().code == Error::entry);
			other = input;
			other.resource = Resource::uniform;
			require(inspect(code, other).error().code == Error::resource);
			require(inspect(rewrite(code, false, true), input).error().code == Error::ambiguous);
			stripped.pop_back();
			require(inspect(stripped, input).error().code == Error::invalid);
			code.at(3) = 1;
			require(inspect(code, input).error().code == Error::invalid);
			matrices(path, Major::column);
			matrices(root / "precise-row" / kind, Major::row);
		}
	}
} // namespace gpu_tests
