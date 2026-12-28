#ifndef FCC_PIECE_CACHE_SLANG
#define FCC_PIECE_CACHE_SLANG
#include "FCCBasis.slang"

// fccAssemble has exactly 16 independent FP32 outputs. Reconstruct the
// four dependent terms in the same order and sign as FCCBasis.slang.
struct FCCPackedPiece
{
    float4 a, b, c, d;
};

FCCPackedPiece fccPackPiece(FCCPiece p)
{
    FCCPackedPiece q;
    q.a = float4(p.p[0], p.p[1], p.p[2], p.p[3]);
    q.b = float4(p.p[4], p.p[5], p.p[6], p.p[7]);
    q.c = float4(p.p[8], p.p[9], p.p[10], p.p[11]);
    q.d = float4(p.p[12], p.p[13], p.p[16], p.p[19]);
    return q;
}

FCCPiece fccUnpackPiece(FCCPackedPiece q)
{
    FCCPiece p;
    p.p[0] = q.a.x;  p.p[1] = q.a.y;   p.p[2] = q.a.z;   p.p[3] = q.a.w;
    p.p[4] = q.b.x;  p.p[5] = q.b.y;   p.p[6] = q.b.z;   p.p[7] = q.b.w;
    p.p[8] = q.c.x;  p.p[9] = q.c.y;   p.p[10] = q.c.z;  p.p[11] = q.c.w;
    p.p[12] = q.d.x; p.p[13] = q.d.y;  p.p[14] = 0.f;    p.p[15] = -q.d.x;
    p.p[16] = q.d.z; p.p[17] = -q.c.x; p.p[18] = -q.b.z; p.p[19] = q.d.w;
    return p;
}
#endif
