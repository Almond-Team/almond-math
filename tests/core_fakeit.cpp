#include <fakeit.hpp>

#include "almond/math/core/arithmetic.hpp"

namespace
{
	class CoefficientSource
	{
	public:
		virtual ~CoefficientSource() = default;
		virtual double read(int index) = 0;
	};
} // namespace

int main()
{
	fakeit::Mock<CoefficientSource> source;
	fakeit::When(Method(source, read).Using(3)).Return(2.0);

	const auto result = almond::math::add(source.get().read(3), 5.0);

	fakeit::Verify(Method(source, read).Using(3)).Once();
	return result == 7.0 ? 0 : 1;
}
