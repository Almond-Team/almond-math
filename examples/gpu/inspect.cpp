#include <fstream>

#include "almond/math/interop/spirv/inspect.hpp"
auto main(int argc, char** argv) -> int
{
	if (argc != 2)
		return 2;
	std::ifstream in(argv[1], std::ios::binary | std::ios::ate);
	const auto n = static_cast<std::streamoff>(in.tellg());
	if (n <= 0 || n % 4)
		return 2;
	std::vector<std::uint32_t> words(static_cast<std::size_t>(n / 4));
	in.seekg(0);
	if (!in.read(reinterpret_cast<char*>(words.data()), n))
		return 2;
	using namespace almond::math;
	using namespace interop::spirv;
	auto info = inspect(words, {Stage::compute, "main", 0, 0, gpu::Resource::storage, Convention::slang});
	if (!info)
		return 1;
	auto data = gpu::array(gpu::Format{}.field(gpu::Scalar::uint), gpu::Layout::std430);
	return compare({gpu::Resource::storage, gpu::Layout::std430, gpu::record(gpu::Layout::std430, {data})}, *info)
	               .empty() ?
	           0 :
	           1;
}
