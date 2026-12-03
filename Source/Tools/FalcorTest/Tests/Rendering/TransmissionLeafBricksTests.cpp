#include "Testing/UnitTest.h"
#include "../../../../RenderPasses/Voxelization/TransmissionLeafBricks.h"

namespace Falcor
{
CPU_TEST(TransmissionLeafBricks)
{
    const std::vector<uint32_t> levelStart{0, 1, 2, 4, 9, 15};
    // Two neighboring bricks. The first has leaves at Morton bits 0, 7, 31, 32
    // and 63. The second has bit 12. Payload indices need only be contiguous
    // within each brick and need not equal the corresponding BFS node indices.
    std::vector<OctreeNode> nodes{
        {1, 0x01, 0},
        {2, 0x05, 0},
        {4, 0x99, 0}, {8, 0x02, 0},
        {9, 0x81, 0}, {11, 0x80, 0}, {12, 0x01, 0}, {13, 0x80, 0}, {14, 0x10, 0},
        {0, 0, 41}, {0, 0, 42}, {0, 0, 43}, {0, 0, 44}, {0, 0, 45}, {0, 0, 7}
    };
    const auto bricks = buildLeafBricks(nodes, levelStart, 46);
    ASSERT_EQ(bricks.size(), 2u);
    EXPECT_EQ(bricks[0].x, 0x80000081u);
    EXPECT_EQ(bricks[0].y, 0x80000001u);
    EXPECT_EQ(bricks[0].z, 41u);
    EXPECT_EQ(bricks[1].x, 0x1000u);
    EXPECT_EQ(bricks[1].y, 0u);
    EXPECT_EQ(bricks[1].z, 7u);

    EXPECT_TRUE(buildLeafBricks(nodes, {0, 1, 2, 4, 20, 15}, 46).empty());
    EXPECT_TRUE(buildLeafBricks(nodes, {0, 1, 2, 4, 9, 16}, 46).empty());
    EXPECT_TRUE(buildLeafBricks(nodes, levelStart, 45).empty());
    nodes[12].dataIndex = 4;
    EXPECT_TRUE(buildLeafBricks(nodes, levelStart, 46).empty());
    nodes[12].dataIndex = 44;
    nodes[5].childBase = 12;
    EXPECT_TRUE(buildLeafBricks(nodes, levelStart, 46).empty());
    nodes[5].childBase = 11;
    nodes[3].childMask = 0;
    EXPECT_TRUE(buildLeafBricks(nodes, levelStart, 46).empty());

    const std::vector<OctreeNode> shallow{{1, 1, 0}, {2, 1, 1}, {3, 1, 2}, {0, 0, 3}};
    EXPECT_TRUE(buildLeafBricks(shallow, {0, 1, 2, 3, 4}, 4).empty());
}
} // namespace Falcor
