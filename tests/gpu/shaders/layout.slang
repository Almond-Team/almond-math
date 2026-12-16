struct Node { float3 xyz; float radius; uint flag; };
struct Scene { float4 header; Node instances[1000]; float2x3 m; };
[[vk::binding(2,1)]] ConstantBuffer<Scene> scene;
[[vk::binding(1,0)]] RWStructuredBuffer<uint> results;
[shader("compute")]
[numthreads(1,1,1)]
void main(uint3 tid:SV_DispatchThreadID) {
    results[tid.x] = scene.instances[tid.x].flag + asuint(scene.m[0][1]);
}
