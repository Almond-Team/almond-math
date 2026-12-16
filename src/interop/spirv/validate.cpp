#include <memory>
#include <spirv-tools/libspirv.h>

#include "almond/math/interop/spirv/validate.hpp"
namespace almond::math::interop::spirv
{
	auto validate(std::span<const std::uint32_t> words) -> std::expected<void, std::string>
	{
		if (words.empty())
			return std::unexpected("empty SPIR-V module");
		const std::unique_ptr<spv_context_t, decltype(&spvContextDestroy)> context{spvContextCreate(SPV_ENV_VULKAN_1_2),
		                                                                           spvContextDestroy};
		if (!context)
			return std::unexpected("SPIR-V context unavailable");
		spv_diagnostic raw{};
		const auto status = spvValidateBinary(context.get(), words.data(), words.size(), &raw);
		const std::unique_ptr<spv_diagnostic_t, decltype(&spvDiagnosticDestroy)> diagnostic{raw, spvDiagnosticDestroy};
		if (status != SPV_SUCCESS)
			return std::unexpected(diagnostic ? std::string{diagnostic->error} : std::string{"invalid module"});
		return {};
	}
} // namespace almond::math::interop::spirv
