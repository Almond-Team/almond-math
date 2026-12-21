import almond.math.types;
import almond.math.philox;

namespace almond
{
    // Joe-Kuo D(6) parameters from Boost.Random 1.89.0, Copyright Justinas Vygintas Daugmaudis 2010-2018.
// Distributed under the Boost Software License 1.0, see third_party/sobol/LICENSE_1_0.txt.
    static const uint2 joeKuo[32]={
        uint2(0u,0u),
        uint2(3u,1u),
        uint2(7u,7u),
        uint2(11u,15u),
        uint2(13u,11u),
        uint2(19u,219u),
        uint2(25u,879u),
        uint2(37u,17771u),
        uint2(41u,5483u),
        uint2(47u,20219u),
        uint2(55u,1131u),
        uint2(59u,11467u),
        uint2(61u,32111u),
        uint2(67u,1613407u),
        uint2(91u,710603u),
        uint2(97u,1634127u),
        uint2(103u,171979u),
        uint2(109u,833487u),
        uint2(115u,2018667u),
        uint2(131u,216522495u),
        uint2(137u,145209215u),
        uint2(143u,133275483u),
        uint2(145u,111969903u),
        uint2(157u,225552207u),
        uint2(167u,67038543u),
        uint2(171u,129289963u),
        uint2(185u,145132783u),
        uint2(191u,2721659u),
        uint2(193u,124368255u),
        uint2(203u,86959707u),
        uint2(211u,115400559u),
        uint2(213u,37598463u)
    };

    public Checked<uint> sobolWord(uint index, uint dimension)
    {
        if (dimension>=32) return {0,Status.outOfRange};
        uint gray=index^(index>>1);
        if (dimension==0) return {reversebits(gray),Status.ok};
        uint2 params=joeKuo[dimension];
        uint degree=firstbithigh(params.x);
        uint history[8]={0,0,0,0,0,0,0,0};
        uint word=0;
        for (uint j=0;gray!=0;++j)
        {
            uint v=0;
            if (j<degree)
            {
                v=params.y<<(31-j);
                params.y>>=j+1;
            }
            else
            {
                v=history[(j-degree)&7];
                v^=v>>degree;
                for (uint k=1;k<degree;++k)
                    if (((params.x>>(degree-k))&1)!=0) v^=history[(j-k)&7];
            }
            history[j&7]=v;
            if ((gray&1)!=0) word^=v;
            gray>>=1;
        }
        return {word,Status.ok};
    }

    public Checked<uint> scrambledSobol(uint index, uint dimension, uint2 key)
    {
        Checked<uint> word=sobolWord(index,dimension);
        if (word.status!=Status.ok) return word;
        uint4 mask=philox4x32_10(uint4(dimension,0x534f424cu,0,0),key);
        uint x=word.value;
        x^=(x>>1)&mask.x;
        x^=(x>>5)&mask.y;
        x^=(x>>11)&mask.z;
        return {x^mask.w,Status.ok};
    }
}
