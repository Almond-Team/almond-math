namespace almond
{
    // WXYZ throughout. These records have different invariants despite equal strides.
    public struct Spin4Pair { public float4 left; public float4 right; }
    public struct RigidPair { public float4 real; public float4 dual; }
    public struct Tensor234 { public float values[36]; public uint4 stridesCapacity; }
    public struct Bivector3 { public float4 xy_xz_yz; }
    public struct Pose3 { public float4 wxyz; public float4 translation; }
    public struct PoseJacobian { public float rows[12]; public uint4 sideRowsColumnsStride; }
}
