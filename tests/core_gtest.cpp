#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include "almond/math/core/arithmetic.hpp"

namespace
{
	class CoefficientSource
	{
	public:
		virtual ~CoefficientSource() = default;
		virtual double read(int index) = 0;
	};

	class MockCoefficientSource : public CoefficientSource
	{
	public:
		MOCK_METHOD(double, read, (int index), (override));
	};
} // namespace

TEST(CoreArithmetic, AddsTwoCoefficients)
{
	EXPECT_DOUBLE_EQ(almond::math::add(-2.0, 5.0), 3.0);
}

TEST(CoreArithmetic, AddsCoefficientFromExpectedCall)
{
	MockCoefficientSource source;
	EXPECT_CALL(source, read(3)).WillOnce(testing::Return(2.0));

	EXPECT_DOUBLE_EQ(almond::math::add(source.read(3), 5.0), 7.0);
}

int main(int argc, char** argv)
{
	testing::InitGoogleMock(&argc, argv);
	return RUN_ALL_TESTS();
}
