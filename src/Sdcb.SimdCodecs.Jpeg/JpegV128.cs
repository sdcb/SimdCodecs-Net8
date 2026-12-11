using System.Diagnostics.CodeAnalysis;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
#if !NET9_0_OR_GREATER
using System.Runtime.Intrinsics.Arm;
using System.Runtime.Intrinsics.X86;
#endif
using System.Runtime.Intrinsics.Wasm;

namespace Sdcb.SimdCodecs.Jpeg;

/// <summary>
/// Vector128 operations whose portable form Mono AOT (browser-wasm) does not lower to one
/// instruction: it compiles <c>Vector128.ShiftLeft</c> / <c>ShiftRightLogical</c> to an
/// out-of-line call, and <c>Vector128.Create(span)</c> / <c>CopyTo(span)</c> likewise; its
/// <c>ConvertToSingle</c> / <c>ConvertToInt32Native</c> spill the vector and rebuild it from
/// two 64-bit halves around the one instruction.
/// On wasm these take the <see cref="PackedSimd"/> instruction; everywhere else
/// <see cref="PackedSimd.IsSupported"/> is a JIT-time false and the portable call remains.
/// Both forms are the same IEEE / integer operation (int → float rounds to nearest-even
/// either way; float → int truncates, and callers clamp to range first), so the bits agree.
/// </summary>
internal static class V128
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector128<int> ShiftLeft(Vector128<int> v, [ConstantExpected] int n) =>
        PackedSimd.IsSupported ? PackedSimd.ShiftLeft(v, n) : Vector128.ShiftLeft(v, n);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector128<uint> ShiftLeft(Vector128<uint> v, [ConstantExpected] int n) =>
        PackedSimd.IsSupported ? PackedSimd.ShiftLeft(v, n) : Vector128.ShiftLeft(v, n);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector128<ushort> ShiftLeft(Vector128<ushort> v, [ConstantExpected] int n) =>
        PackedSimd.IsSupported ? PackedSimd.ShiftLeft(v, n) : Vector128.ShiftLeft(v, n);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector128<int> ShiftRightLogical(Vector128<int> v, [ConstantExpected] int n) =>
        PackedSimd.IsSupported ? PackedSimd.ShiftRightLogical(v, n) : Vector128.ShiftRightLogical(v, n);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector128<ushort> ShiftRightLogical(Vector128<ushort> v, [ConstantExpected] int n) =>
        PackedSimd.IsSupported ? PackedSimd.ShiftRightLogical(v, n) : Vector128.ShiftRightLogical(v, n);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector128<float> ConvertToSingle(Vector128<int> v) =>
        PackedSimd.IsSupported ? PackedSimd.ConvertToSingle(v) : Vector128.ConvertToSingle(v);

    /// <summary>Truncating float → int for lanes already in int range (the result is unspecified outside it).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector128<int> ConvertToInt32Native(Vector128<float> v)
    {
        if (PackedSimd.IsSupported)
            return PackedSimd.ConvertToInt32Saturate(v);
#if NET9_0_OR_GREATER
        return Vector128.ConvertToInt32Native(v);
#else
        if (Sse2.IsSupported)
            return Sse2.ConvertToVector128Int32WithTruncation(v);
        if (AdvSimd.IsSupported)
            return AdvSimd.ConvertToInt32RoundToZero(v);
        return Vector128.ConvertToInt32(v);
#endif
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector128<float> MinNative(Vector128<float> a, Vector128<float> b)
    {
#if NET9_0_OR_GREATER
        return Vector128.MinNative(a, b);
#else
        if (Sse.IsSupported)
            return Sse.Min(a, b);
        if (AdvSimd.IsSupported)
            return AdvSimd.Min(a, b);
        return Vector128.Min(a, b);
#endif
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector128<float> MaxNative(Vector128<float> a, Vector128<float> b)
    {
#if NET9_0_OR_GREATER
        return Vector128.MaxNative(a, b);
#else
        if (Sse.IsSupported)
            return Sse.Max(a, b);
        if (AdvSimd.IsSupported)
            return AdvSimd.Max(a, b);
        return Vector128.Max(a, b);
#endif
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector128<float> Round(Vector128<float> v)
    {
#if NET9_0_OR_GREATER
        return Vector128.Round(v);
#else
        if (Sse41.IsSupported)
            return Sse41.RoundToNearestInteger(v);
        if (AdvSimd.IsSupported)
            return AdvSimd.RoundToNearest(v);
        return Vector128.Create(
            MathF.Round(v.GetElement(0)),
            MathF.Round(v.GetElement(1)),
            MathF.Round(v.GetElement(2)),
            MathF.Round(v.GetElement(3)));
#endif
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector128<ulong> ShiftLeft(Vector128<ulong> v, [ConstantExpected] int n) =>
        PackedSimd.IsSupported ? PackedSimd.ShiftLeft(v, n) : Vector128.ShiftLeft(v, n);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector128<ulong> ShiftRightLogical(Vector128<ulong> v, [ConstantExpected] int n) =>
        PackedSimd.IsSupported ? PackedSimd.ShiftRightLogical(v, n) : Vector128.ShiftRightLogical(v, n);
}

internal static class V256
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector256<int> ConvertToInt32Native(Vector256<float> v)
    {
#if NET9_0_OR_GREATER
        return Vector256.ConvertToInt32Native(v);
#else
        return Avx.IsSupported ? Avx.ConvertToVector256Int32WithTruncation(v) : Vector256.ConvertToInt32(v);
#endif
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector256<float> MinNative(Vector256<float> a, Vector256<float> b)
    {
#if NET9_0_OR_GREATER
        return Vector256.MinNative(a, b);
#else
        return Avx.IsSupported ? Avx.Min(a, b) : Vector256.Min(a, b);
#endif
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector256<float> MaxNative(Vector256<float> a, Vector256<float> b)
    {
#if NET9_0_OR_GREATER
        return Vector256.MaxNative(a, b);
#else
        return Avx.IsSupported ? Avx.Max(a, b) : Vector256.Max(a, b);
#endif
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector256<float> Round(Vector256<float> v)
    {
#if NET9_0_OR_GREATER
        return Vector256.Round(v);
#else
        return Avx.IsSupported ? Avx.RoundToNearestInteger(v) : Vector256.Create(V128.Round(v.GetLower()), V128.Round(v.GetUpper()));
#endif
    }
}
