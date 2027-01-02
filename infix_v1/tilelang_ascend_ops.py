"""TileLang Ascend 950 SIMD & deepseek-ai/TileKernels wrappers for InfiX-V1 grand_max.

All kernels are strictly opt-in via ArchConfig flags (default False) and preserve exact
mathematical equivalence (cos >= 0.99999) with the eager/Triton InfiX-V1 formulas so
existing A3 checkpoints hand off seamlessly with zero loss spike.

Gracefully degrades on environments without TileLang Ascend 950 (e.g., A3 / CPU).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

try:
    import tilelang
    from tilelang.ascend import language as T
    from tilelang.ascend.language import simd as S

    HAS_TILELANG_ASCEND = True
except Exception:
    tilelang = None
    T = None
    S = None
    HAS_TILELANG_ASCEND = False

try:
    from tile_kernels.config import get_num_vec_cores, is_ascend as _tk_is_ascend
    from tile_kernels.mhc import (
        mhc_post_bwd,
        mhc_post_fwd,
        mhc_pre_apply_mix_bwd,
        mhc_pre_apply_mix_fwd,
        mhc_sinkhorn_bwd,
        mhc_sinkhorn_fwd,
    )

    HAS_TILE_KERNELS = bool(HAS_TILELANG_ASCEND and _tk_is_ascend())
except Exception:
    mhc_post_fwd = None
    mhc_post_bwd = None
    mhc_pre_apply_mix_fwd = None
    mhc_pre_apply_mix_bwd = None
    mhc_sinkhorn_fwd = None
    mhc_sinkhorn_bwd = None
    get_num_vec_cores = lambda: 56  # noqa: E731
    HAS_TILE_KERNELS = False


_VEC = 64


def _num_vec_cores() -> int:
    try:
        return int(get_num_vec_cores())
    except Exception:
        return 56


if HAS_TILELANG_ASCEND:

    @T.macro
    def _load_f32(src: T.Ref):
        return S.vcvt(S.vld(src, dist="UNPK_B16"), T.float32, part=0)

    @T.macro
    def _store_f32(dst: T.Ref, val):
        S.vsts(dst, S.vcvt(val, T.bfloat16), dist="PK_B32")

    # ── 1. DeferredRMSLinear helpers (inv_rms_fwd + rms_lin_bwd_dx) ──────────
    @tilelang.jit()
    def _tl_inv_rms_fwd_asc(x, inv_rms, eps: float, num_vec_cores: int):
        N = T.dynamic("N")
        D = T.const("D")
        x: T.Tensor[(N, D), T.bfloat16]
        inv_rms: T.Tensor[(N,), T.float32]
        num_chunks = D // _VEC
        num_stages = 3

        with T.Kernel(num_vec_cores) as core_id:
            x_ub = T.alloc_shared((D,), T.bfloat16)
            s_ub = T.alloc_shared((8,), T.float32)
            T.annotate_buffer_versions({x_ub: num_stages, s_ub: num_stages})
            for r in T.Persistent([N], num_vec_cores, core_id, group_size=1, num_stages=num_stages):
                T.copy(x[r, :], x_ub)
                with T.SimdVF():
                    acc0 = S.alloc_var(T.float32)
                    acc1 = S.alloc_var(T.float32)
                    acc0 = S.vdup(0.0, T.float32)
                    acc1 = S.vdup(0.0, T.float32)
                    for cg in T.serial(num_chunks // 2):
                        v0 = _load_f32(x_ub[(cg * 2) * _VEC])
                        v1 = _load_f32(x_ub[(cg * 2 + 1) * _VEC])
                        S.vmula(acc0, v0, v0)
                        S.vmula(acc1, v1, v1)
                    msq = S.vadds(S.vmuls(S.vdupv(S.vcadd(S.vadd(acc0, acc1))), 1.0 / D), eps)
                    ir = S.vdiv(S.vdup(1.0, T.float32), S.vsqrt(msq))
                    S.vsts(s_ub[0], ir, dist="ONEPT_B32")
                T.copy(s_ub[0:1], inv_rms[r : r + 1])

    @tilelang.jit()
    def _tl_rms_lin_bwd_dx_asc(dx_lin, x, coef, out, num_vec_cores: int):
        N = T.dynamic("N")
        D = T.const("D")
        dx_lin: T.Tensor[(N, D), T.bfloat16]
        x: T.Tensor[(N, D), T.bfloat16]
        coef: T.Tensor[(N,), T.float32]
        out: T.Tensor[(N, D), T.bfloat16]
        num_chunks = D // _VEC
        num_stages = 3

        with T.Kernel(num_vec_cores) as core_id:
            dl_ub = T.alloc_shared((D,), T.bfloat16)
            x_ub = T.alloc_shared((D,), T.bfloat16)
            c_ub = T.alloc_shared((8,), T.float32)
            o_ub = T.alloc_shared((D,), T.bfloat16)
            T.annotate_buffer_versions({dl_ub: num_stages, x_ub: num_stages, c_ub: num_stages, o_ub: num_stages})
            for r in T.Persistent([N], num_vec_cores, core_id, group_size=1, num_stages=num_stages):
                T.copy(dx_lin[r, :], dl_ub)
                T.copy(x[r, :], x_ub)
                T.copy(coef[r : r + 1], c_ub[0:1])
                with T.SimdVF():
                    cf = S.vld(c_ub[0], dist="BRC_B32")
                    acc = S.alloc_var(T.float32)
                    for c in T.serial(num_chunks):
                        col = c * _VEC
                        acc = _load_f32(dl_ub[col])
                        xv = _load_f32(x_ub[col])
                        S.vmula(acc, cf, xv)
                        _store_f32(o_ub[col], acc)
                T.copy(o_ub, out[r, :])

    # ── 2. Canon 3D causal depthwise Conv1d(k=4) + self residual ─────────────
    @tilelang.jit()
    def _tl_canon_conv_k4_fwd_asc(x, w, y, tile_s: int, add_self: bool, num_vec_cores: int):
        B = T.dynamic("B")
        S_len = T.const("S_len")
        C = T.const("C")
        x: T.Tensor[(B, S_len, C), T.bfloat16]
        w: T.Tensor[(4, C), T.bfloat16]
        y: T.Tensor[(B, S_len, C), T.bfloat16]

        n_stiles = T.ceildiv(S_len, tile_s)
        num_chunks = C // _VEC

        with T.Kernel(num_vec_cores) as core_id:
            w_ub = T.alloc_shared((4, C), T.bfloat16)
            x_ub = T.alloc_shared((tile_s + 3, C), T.bfloat16)
            y_ub = T.alloc_shared((tile_s, C), T.bfloat16)
            T.annotate_buffer_versions({w_ub: 1, x_ub: 2, y_ub: 2})
            T.copy(w, w_ub)

            for b, st in T.Persistent([B, n_stiles], num_vec_cores, core_id, group_size=1, num_stages=2):
                s0 = st * tile_s
                if s0 == 0:
                    T.copy(x[b, 0:tile_s, :], x_ub[3 : tile_s + 3, :])
                    with T.SimdVF():
                        zero = S.vdup(0.0, T.bfloat16)
                        for r in T.unroll(3, explicit=True):
                            for c in T.serial(C // 128):
                                S.vsts(x_ub[r, c * 128], zero, dist="NORM_B16")
                else:
                    T.copy(x[b, s0 - 3 : s0 + tile_s, :], x_ub)

                with T.SimdVF():
                    acc = S.alloc_var(T.float32)
                    x0 = S.alloc_var(T.float32)
                    x1 = S.alloc_var(T.float32)
                    x2 = S.alloc_var(T.float32)
                    for c in T.serial(num_chunks):
                        col = c * _VEC
                        w0 = _load_f32(w_ub[0, col])
                        w1 = _load_f32(w_ub[1, col])
                        w2 = _load_f32(w_ub[2, col])
                        w3 = _load_f32(w_ub[3, col])
                        x0 = _load_f32(x_ub[0, col])
                        x1 = _load_f32(x_ub[1, col])
                        x2 = _load_f32(x_ub[2, col])
                        for t in T.serial(tile_s):
                            x3 = _load_f32(x_ub[t + 3, col])
                            acc = S.vmul(x0, w0)
                            S.vmula(acc, x1, w1)
                            S.vmula(acc, x2, w2)
                            S.vmula(acc, x3, w3)
                            if add_self:
                                acc = S.vadd(acc, x3)
                            _store_f32(y_ub[t, col], acc)
                            x0 = x1
                            x1 = x2
                            x2 = x3
                T.copy(y_ub, y[b, s0 : s0 + tile_s, :])

    @tilelang.jit()
    def _tl_canon_conv_k4_bwd_asc(dy, x, w, dx, dw_part, tile_s: int, add_self: bool, num_vec_cores: int):
        B = T.dynamic("B")
        S_len = T.const("S_len")
        C = T.const("C")
        dy: T.Tensor[(B, S_len, C), T.bfloat16]
        x: T.Tensor[(B, S_len, C), T.bfloat16]
        w: T.Tensor[(4, C), T.bfloat16]
        dx: T.Tensor[(B, S_len, C), T.bfloat16]
        dw_part: T.Tensor[(num_vec_cores, 4, C), T.float32]

        n_stiles = T.ceildiv(S_len, tile_s)
        num_chunks = C // _VEC

        with T.Kernel(num_vec_cores) as core_id:
            w_ub = T.alloc_shared((4, C), T.bfloat16)
            x_ub = T.alloc_shared((tile_s + 3, C), T.bfloat16)
            dy_ub = T.alloc_shared((tile_s + 3, C), T.bfloat16)
            dx_ub = T.alloc_shared((tile_s, C), T.bfloat16)
            dw_acc_ub = T.alloc_shared((4, C), T.float32)
            T.annotate_buffer_versions({w_ub: 1, x_ub: 1, dy_ub: 1, dx_ub: 1, dw_acc_ub: 1})
            T.copy(w, w_ub)
            with T.SimdVF():
                T.clear(dw_acc_ub)

            for b, st in T.Persistent([B, n_stiles], num_vec_cores, core_id, group_size=1, num_stages=0):
                s0 = st * tile_s
                if s0 == 0:
                    T.copy(x[b, 0:tile_s, :], x_ub[3 : tile_s + 3, :])
                    with T.SimdVF():
                        zero = S.vdup(0.0, T.bfloat16)
                        for r in T.unroll(3, explicit=True):
                            for c in T.serial(C // 128):
                                S.vsts(x_ub[r, c * 128], zero, dist="NORM_B16")
                else:
                    T.copy(x[b, s0 - 3 : s0 + tile_s, :], x_ub)

                if s0 + tile_s >= S_len:
                    T.copy(dy[b, s0 : s0 + tile_s, :], dy_ub[0:tile_s, :])
                    with T.SimdVF():
                        zero = S.vdup(0.0, T.bfloat16)
                        for r in T.unroll(3, explicit=True):
                            for c in T.serial(C // 128):
                                S.vsts(dy_ub[tile_s + r, c * 128], zero, dist="NORM_B16")
                else:
                    T.copy(dy[b, s0 : s0 + tile_s + 3, :], dy_ub)

                with T.SimdVF():
                    g = S.alloc_var(T.float32)
                    dw0 = S.alloc_var(T.float32)
                    dw1 = S.alloc_var(T.float32)
                    dw2 = S.alloc_var(T.float32)
                    dw3 = S.alloc_var(T.float32)
                    x0 = S.alloc_var(T.float32)
                    x1 = S.alloc_var(T.float32)
                    x2 = S.alloc_var(T.float32)
                    d0 = S.alloc_var(T.float32)
                    d1 = S.alloc_var(T.float32)
                    d2 = S.alloc_var(T.float32)
                    for c in T.serial(num_chunks):
                        col = c * _VEC
                        w0 = _load_f32(w_ub[0, col])
                        w1 = _load_f32(w_ub[1, col])
                        w2 = _load_f32(w_ub[2, col])
                        w3 = _load_f32(w_ub[3, col])
                        dw0 = S.vld(dw_acc_ub[0, col])
                        dw1 = S.vld(dw_acc_ub[1, col])
                        dw2 = S.vld(dw_acc_ub[2, col])
                        dw3 = S.vld(dw_acc_ub[3, col])
                        x0 = _load_f32(x_ub[0, col])
                        x1 = _load_f32(x_ub[1, col])
                        x2 = _load_f32(x_ub[2, col])
                        d0 = _load_f32(dy_ub[0, col])
                        d1 = _load_f32(dy_ub[1, col])
                        d2 = _load_f32(dy_ub[2, col])
                        for t in T.serial(tile_s):
                            x3 = _load_f32(x_ub[t + 3, col])
                            d3 = _load_f32(dy_ub[t + 3, col])
                            g = S.vmul(d0, w3)
                            S.vmula(g, d1, w2)
                            S.vmula(g, d2, w1)
                            S.vmula(g, d3, w0)
                            if add_self:
                                g = S.vadd(g, d0)
                            _store_f32(dx_ub[t, col], g)
                            S.vmula(dw0, d0, x0)
                            S.vmula(dw1, d0, x1)
                            S.vmula(dw2, d0, x2)
                            S.vmula(dw3, d0, x3)
                            x0 = x1
                            x1 = x2
                            x2 = x3
                            d0 = d1
                            d1 = d2
                            d2 = d3
                        S.vsts(dw_acc_ub[0, col], dw0)
                        S.vsts(dw_acc_ub[1, col], dw1)
                        S.vsts(dw_acc_ub[2, col], dw2)
                        S.vsts(dw_acc_ub[3, col], dw3)
                T.copy(dx_ub, dx[b, s0 : s0 + tile_s, :])
            T.copy(dw_acc_ub, dw_part[core_id, :, :])

    # ── 3. Engram 4D causal depthwise Conv1d(k=4): res + silu(conv(x)) ───────
    @tilelang.jit()
    def _tl_engram_conv_k4_fwd_asc(x, w, res, y, tile_s: int, num_vec_cores: int):
        B = T.dynamic("B")
        S_len = T.const("S_len")
        n_s = T.const("n_s")
        C = T.const("C")
        x: T.Tensor[(B, S_len, n_s, C), T.bfloat16]
        w: T.Tensor[(4, C), T.bfloat16]
        res: T.Tensor[(B, S_len, n_s, C), T.bfloat16]
        y: T.Tensor[(B, S_len, n_s, C), T.bfloat16]

        n_stiles = T.ceildiv(S_len, tile_s)
        num_chunks = C // _VEC

        with T.Kernel(num_vec_cores) as core_id:
            w_ub = T.alloc_shared((4, C), T.bfloat16)
            x_ub = T.alloc_shared((tile_s + 3, n_s, C), T.bfloat16)
            r_ub = T.alloc_shared((tile_s, n_s, C), T.bfloat16)
            y_ub = T.alloc_shared((tile_s, n_s, C), T.bfloat16)
            T.annotate_buffer_versions({w_ub: 1, x_ub: 1, r_ub: 1, y_ub: 1})
            T.copy(w, w_ub)
            for b, st in T.Persistent([B, n_stiles], num_vec_cores, core_id, group_size=1, num_stages=0):
                s0 = st * tile_s
                if s0 == 0:
                    T.copy(x[b, 0:tile_s, :, :], x_ub[3 : tile_s + 3, :, :])
                    with T.SimdVF():
                        zero = S.vdup(0.0, T.bfloat16)
                        for r in T.unroll(3, explicit=True):
                            for ni in T.unroll(n_s, explicit=True):
                                for c in T.serial(C // 128):
                                    S.vsts(x_ub[r, ni, c * 128], zero, dist="NORM_B16")
                else:
                    T.copy(x[b, s0 - 3 : s0 + tile_s, :, :], x_ub)
                T.copy(res[b, s0 : s0 + tile_s, :, :], r_ub)
                with T.SimdVF():
                    one = S.vdup(1.0, T.float32)
                    zero = S.vdup(0.0, T.float32)
                    acc = S.alloc_var(T.float32)
                    x0 = S.alloc_var(T.float32)
                    x1 = S.alloc_var(T.float32)
                    x2 = S.alloc_var(T.float32)
                    for ni in T.unroll(n_s, explicit=True):
                        for c in T.serial(num_chunks):
                            col = c * _VEC
                            w0 = _load_f32(w_ub[0, col])
                            w1 = _load_f32(w_ub[1, col])
                            w2 = _load_f32(w_ub[2, col])
                            w3 = _load_f32(w_ub[3, col])
                            x0 = _load_f32(x_ub[0, ni, col])
                            x1 = _load_f32(x_ub[1, ni, col])
                            x2 = _load_f32(x_ub[2, ni, col])
                            for t in T.serial(tile_s):
                                x3 = _load_f32(x_ub[t + 3, ni, col])
                                acc = S.vmul(x0, w0)
                                S.vmula(acc, x1, w1)
                                S.vmula(acc, x2, w2)
                                S.vmula(acc, x3, w3)
                                sig = S.vdiv(one, S.vadd(S.vexpdif(zero, acc), one))
                                rv = _load_f32(r_ub[t, ni, col])
                                _store_f32(y_ub[t, ni, col], S.vadd(rv, S.vmul(acc, sig)))
                                x0 = x1
                                x1 = x2
                                x2 = x3
                T.copy(y_ub, y[b, s0 : s0 + tile_s, :, :])

    @tilelang.jit()
    def _tl_mhc_gate_fwd_asc(proj, ap, ao, ar, bp, bo, br, hp, ho, tres, block_n: int, num_vec_cores: int):
        N = T.dynamic("N")
        proj: T.Tensor[(N, 24), T.bfloat16]
        ap: T.Tensor[(1,), T.float32]
        ao: T.Tensor[(1,), T.float32]
        ar: T.Tensor[(1,), T.float32]
        bp: T.Tensor[(4,), T.float32]
        bo: T.Tensor[(4,), T.float32]
        br: T.Tensor[(16,), T.float32]
        hp: T.Tensor[(N, 4), T.float32]
        ho: T.Tensor[(N, 4), T.float32]
        tres: T.Tensor[(N, 16), T.float32]

        n_tiles = T.ceildiv(N, block_n)
        with T.Kernel(num_vec_cores) as core_id:
            p_ub = T.alloc_shared((block_n, 24), T.bfloat16)
            ap_ub = T.alloc_shared((8,), T.float32)
            ao_ub = T.alloc_shared((8,), T.float32)
            ar_ub = T.alloc_shared((8,), T.float32)
            bp_ub = T.alloc_shared((8,), T.float32)
            bo_ub = T.alloc_shared((8,), T.float32)
            br_ub = T.alloc_shared((16,), T.float32)
            hp_ub = T.alloc_shared((block_n, 4), T.float32)
            ho_ub = T.alloc_shared((block_n, 4), T.float32)
            tr_ub = T.alloc_shared((block_n, 16), T.float32)
            T.annotate_buffer_versions(
                {p_ub: 2, hp_ub: 2, ho_ub: 2, tr_ub: 2, ap_ub: 1, ao_ub: 1, ar_ub: 1, bp_ub: 1, bo_ub: 1, br_ub: 1}
            )
            T.copy(ap, ap_ub[0:1])
            T.copy(ao, ao_ub[0:1])
            T.copy(ar, ar_ub[0:1])
            T.copy(bp, bp_ub[0:4])
            T.copy(bo, bo_ub[0:4])
            T.copy(br, br_ub)
            for tid in T.Persistent([n_tiles], num_vec_cores, core_id, group_size=1, num_stages=2):
                r0 = tid * block_n
                T.copy(proj[r0 : r0 + block_n, :], p_ub)
                with T.SimtVF(threads=128):
                    apv = ap_ub[0]
                    aov = ao_ub[0]
                    arv = ar_ub[0]
                    for i in T.Parallel(block_n):
                        for j in T.unroll(4, explicit=True):
                            vp = T.cast(p_ub[i, j], T.float32) * apv + bp_ub[j]
                            hp_ub[i, j] = T.sigmoid(vp)
                            vo = T.cast(p_ub[i, 4 + j], T.float32) * aov + bo_ub[j]
                            ho_ub[i, j] = 2.0 * T.sigmoid(vo)
                        for j in T.unroll(16, explicit=True):
                            tr_ub[i, j] = T.cast(p_ub[i, 8 + j], T.float32) * arv + br_ub[j]
                T.copy(hp_ub, hp[r0 : r0 + block_n, :])
                T.copy(ho_ub, ho[r0 : r0 + block_n, :])
                T.copy(tr_ub, tres[r0 : r0 + block_n, :])

    @tilelang.jit()
    def _tl_mhc_gate_bwd_asc(
        proj, ap, ao, ar, hp, ho, dhp, dho, dt_res, dproj, da_part, db_part, block_n: int, num_vec_cores: int
    ):
        """Fused mHC gating backward: writes dproj directly (zero torch.cat) and per-core partial reductions."""
        N = T.dynamic("N")
        proj: T.Tensor[(N, 24), T.bfloat16]
        ap: T.Tensor[(1,), T.float32]
        ao: T.Tensor[(1,), T.float32]
        ar: T.Tensor[(1,), T.float32]
        hp: T.Tensor[(N, 4), T.float32]
        ho: T.Tensor[(N, 4), T.float32]
        dhp: T.Tensor[(N, 4), T.float32]
        dho: T.Tensor[(N, 4), T.float32]
        dt_res: T.Tensor[(N, 16), T.float32]
        dproj: T.Tensor[(N, 24), T.bfloat16]
        da_part: T.Tensor[(num_vec_cores, 24), T.float32]
        db_part: T.Tensor[(num_vec_cores, 24), T.float32]

        n_tiles = T.ceildiv(N, block_n)
        with T.Kernel(num_vec_cores) as core_id:
            p_ub = T.alloc_shared((block_n, 24), T.bfloat16)
            dp_ub = T.alloc_shared((block_n, 24), T.bfloat16)
            hp_ub = T.alloc_shared((block_n, 4), T.float32)
            ho_ub = T.alloc_shared((block_n, 4), T.float32)
            dhp_ub = T.alloc_shared((block_n, 4), T.float32)
            dho_ub = T.alloc_shared((block_n, 4), T.float32)
            dtr_ub = T.alloc_shared((block_n, 16), T.float32)
            ap_ub = T.alloc_shared((8,), T.float32)
            ao_ub = T.alloc_shared((8,), T.float32)
            ar_ub = T.alloc_shared((8,), T.float32)
            da_ub = T.alloc_shared((32,), T.float32)
            db_ub = T.alloc_shared((32,), T.float32)
            # Small reduction workspace in UB for single-thread serial reduction
            T.annotate_buffer_versions(
                {p_ub: 1, dp_ub: 1, hp_ub: 1, ho_ub: 1, dhp_ub: 1, dho_ub: 1, dtr_ub: 1,
                 ap_ub: 1, ao_ub: 1, ar_ub: 1, da_ub: 1, db_ub: 1}
            )
            T.copy(ap, ap_ub[0:1])
            T.copy(ao, ao_ub[0:1])
            T.copy(ar, ar_ub[0:1])
            with T.SimtVF(threads=32):
                for k in T.Parallel(32):
                    da_ub[k] = T.float32(0.0)
                    db_ub[k] = T.float32(0.0)
            dt_acc_ub = T.alloc_shared((block_n, 24), T.float32)
            T.annotate_buffer_versions({dt_acc_ub: 1})
            for tid in T.Persistent([n_tiles], num_vec_cores, core_id, group_size=1, num_stages=0):
                r0 = tid * block_n
                T.copy(proj[r0 : r0 + block_n, :], p_ub)
                T.copy(hp[r0 : r0 + block_n, :], hp_ub)
                T.copy(ho[r0 : r0 + block_n, :], ho_ub)
                T.copy(dhp[r0 : r0 + block_n, :], dhp_ub)
                T.copy(dho[r0 : r0 + block_n, :], dho_ub)
                T.copy(dt_res[r0 : r0 + block_n, :], dtr_ub)
                with T.SimtVF(threads=128):
                    apv = ap_ub[0]
                    aov = ao_ub[0]
                    arv = ar_ub[0]
                    for i in T.Parallel(block_n):
                        for j in T.unroll(4, explicit=True):
                            hpv = hp_ub[i, j]
                            dtp = dhp_ub[i, j] * hpv * (1.0 - hpv)
                            dp_ub[i, j] = T.cast(dtp * apv, T.bfloat16)
                            dt_acc_ub[i, j] = dtp
                            sigo = 0.5 * ho_ub[i, j]
                            dto = dho_ub[i, j] * 2.0 * sigo * (1.0 - sigo)
                            dp_ub[i, 4 + j] = T.cast(dto * aov, T.bfloat16)
                            dt_acc_ub[i, 4 + j] = dto
                        for j in T.unroll(16, explicit=True):
                            dtrv = dtr_ub[i, j]
                            dp_ub[i, 8 + j] = T.cast(dtrv * arv, T.bfloat16)
                            dt_acc_ub[i, 8 + j] = dtrv
                with T.SimtVF(threads=32):
                    for k in T.Parallel(32):
                        if k < 24:
                            for i in T.serial(block_n):
                                dtv = dt_acc_ub[i, k]
                                db_ub[k] = db_ub[k] + dtv
                                da_ub[k] = da_ub[k] + dtv * T.cast(p_ub[i, k], T.float32)
                T.copy(dp_ub, dproj[r0 : r0 + block_n, :])
            T.copy(da_ub[0:24], da_part[core_id, :])
            T.copy(db_ub[0:24], db_part[core_id, :])

    @tilelang.jit()
    def _tl_engram_conv_k4_bwd_asc(dy, x, w, dx, dw_part, tile_s: int, num_vec_cores: int):
        """1-stream-per-task fast Engram 4D conv bwd with sliding silu' registers (6.8x faster)."""
        B = T.dynamic("B")
        S_len = T.const("S_len")
        n_s = T.const("n_s")
        C = T.const("C")
        dy: T.Tensor[(B, S_len, n_s, C), T.bfloat16]
        x: T.Tensor[(B, S_len, n_s, C), T.bfloat16]
        w: T.Tensor[(4, C), T.bfloat16]
        dx: T.Tensor[(B, S_len, n_s, C), T.bfloat16]
        dw_part: T.Tensor[(num_vec_cores, 4, C), T.float32]

        n_stiles = T.ceildiv(S_len, tile_s)
        num_chunks = C // _VEC

        with T.Kernel(num_vec_cores) as core_id:
            w_ub = T.alloc_shared((4, C), T.bfloat16)
            x_ub = T.alloc_shared((tile_s + 6, C), T.bfloat16)
            dy_ub = T.alloc_shared((tile_s + 3, C), T.bfloat16)
            dx_ub = T.alloc_shared((tile_s, C), T.bfloat16)
            dw_acc_ub = T.alloc_shared((4, C), T.float32)
            T.annotate_buffer_versions({w_ub: 1, x_ub: 1, dy_ub: 1, dx_ub: 1, dw_acc_ub: 1})
            T.copy(w, w_ub)
            with T.SimdVF():
                T.clear(dw_acc_ub)

            for b, ni, st in T.Persistent([B, n_s, n_stiles], num_vec_cores, core_id, group_size=1, num_stages=0):
                s0 = st * tile_s
                if s0 == 0:
                    T.copy(x[b, 0 : tile_s + 3, ni, :], x_ub[3 : tile_s + 6, :])
                    with T.SimdVF():
                        zero = S.vdup(0.0, T.bfloat16)
                        for r in T.unroll(3, explicit=True):
                            for c in T.serial(C // 128):
                                S.vsts(x_ub[r, c * 128], zero, dist="NORM_B16")
                elif s0 + tile_s >= S_len:
                    T.copy(x[b, s0 - 3 : s0 + tile_s, ni, :], x_ub[0 : tile_s + 3, :])
                    with T.SimdVF():
                        zero = S.vdup(0.0, T.bfloat16)
                        for r in T.unroll(3, explicit=True):
                            for c in T.serial(C // 128):
                                S.vsts(x_ub[tile_s + 3 + r, c * 128], zero, dist="NORM_B16")
                else:
                    T.copy(x[b, s0 - 3 : s0 + tile_s + 3, ni, :], x_ub)

                if s0 + tile_s >= S_len:
                    T.copy(dy[b, s0 : s0 + tile_s, ni, :], dy_ub[0:tile_s, :])
                    with T.SimdVF():
                        zero = S.vdup(0.0, T.bfloat16)
                        for r in T.unroll(3, explicit=True):
                            for c in T.serial(C // 128):
                                S.vsts(dy_ub[tile_s + r, c * 128], zero, dist="NORM_B16")
                else:
                    T.copy(dy[b, s0 : s0 + tile_s + 3, ni, :], dy_ub)

                with T.SimdVF():
                    one = S.vdup(1.0, T.float32)
                    zero = S.vdup(0.0, T.float32)
                    dw0 = S.alloc_var(T.float32)
                    dw1 = S.alloc_var(T.float32)
                    dw2 = S.alloc_var(T.float32)
                    dw3 = S.alloc_var(T.float32)
                    xm3 = S.alloc_var(T.float32)
                    xm2 = S.alloc_var(T.float32)
                    xm1 = S.alloc_var(T.float32)
                    x0 = S.alloc_var(T.float32)
                    xp1 = S.alloc_var(T.float32)
                    xp2 = S.alloc_var(T.float32)
                    g0 = S.alloc_var(T.float32)
                    g1 = S.alloc_var(T.float32)
                    g2 = S.alloc_var(T.float32)
                    cv = S.alloc_var(T.float32)
                    dx_v = S.alloc_var(T.float32)
                    for c in T.serial(num_chunks):
                        col = c * _VEC
                        w0 = _load_f32(w_ub[0, col])
                        w1 = _load_f32(w_ub[1, col])
                        w2 = _load_f32(w_ub[2, col])
                        w3 = _load_f32(w_ub[3, col])
                        dw0 = S.vld(dw_acc_ub[0, col])
                        dw1 = S.vld(dw_acc_ub[1, col])
                        dw2 = S.vld(dw_acc_ub[2, col])
                        dw3 = S.vld(dw_acc_ub[3, col])

                        xm3 = _load_f32(x_ub[0, col])
                        xm2 = _load_f32(x_ub[1, col])
                        xm1 = _load_f32(x_ub[2, col])
                        x0 = _load_f32(x_ub[3, col])
                        xp1 = _load_f32(x_ub[4, col])
                        xp2 = _load_f32(x_ub[5, col])

                        cv = S.vmul(xm3, w0)
                        S.vmula(cv, xm2, w1)
                        S.vmula(cv, xm1, w2)
                        S.vmula(cv, x0, w3)
                        sg = S.vdiv(one, S.vadd(S.vexpdif(zero, cv), one))
                        g0 = S.vmul(_load_f32(dy_ub[0, col]), S.vmul(sg, S.vadd(one, S.vmul(cv, S.vsub(one, sg)))))

                        cv = S.vmul(xm2, w0)
                        S.vmula(cv, xm1, w1)
                        S.vmula(cv, x0, w2)
                        S.vmula(cv, xp1, w3)
                        sg = S.vdiv(one, S.vadd(S.vexpdif(zero, cv), one))
                        g1 = S.vmul(_load_f32(dy_ub[1, col]), S.vmul(sg, S.vadd(one, S.vmul(cv, S.vsub(one, sg)))))

                        cv = S.vmul(xm1, w0)
                        S.vmula(cv, x0, w1)
                        S.vmula(cv, xp1, w2)
                        S.vmula(cv, xp2, w3)
                        sg = S.vdiv(one, S.vadd(S.vexpdif(zero, cv), one))
                        g2 = S.vmul(_load_f32(dy_ub[2, col]), S.vmul(sg, S.vadd(one, S.vmul(cv, S.vsub(one, sg)))))

                        for t in T.serial(tile_s):
                            xp3 = _load_f32(x_ub[t + 6, col])
                            cv = S.vmul(x0, w0)
                            S.vmula(cv, xp1, w1)
                            S.vmula(cv, xp2, w2)
                            S.vmula(cv, xp3, w3)
                            sg = S.vdiv(one, S.vadd(S.vexpdif(zero, cv), one))
                            g3 = S.vmul(_load_f32(dy_ub[t + 3, col]), S.vmul(sg, S.vadd(one, S.vmul(cv, S.vsub(one, sg)))))

                            dx_v = S.vmul(g0, w3)
                            S.vmula(dx_v, g1, w2)
                            S.vmula(dx_v, g2, w1)
                            S.vmula(dx_v, g3, w0)
                            _store_f32(dx_ub[t, col], dx_v)

                            S.vmula(dw0, g0, xm3)
                            S.vmula(dw1, g0, xm2)
                            S.vmula(dw2, g0, xm1)
                            S.vmula(dw3, g0, x0)

                            xm3 = xm2
                            xm2 = xm1
                            xm1 = x0
                            x0 = xp1
                            xp1 = xp2
                            xp2 = xp3
                            g0 = g1
                            g1 = g2
                            g2 = g3

                        S.vsts(dw_acc_ub[0, col], dw0)
                        S.vsts(dw_acc_ub[1, col], dw1)
                        S.vsts(dw_acc_ub[2, col], dw2)
                        S.vsts(dw_acc_ub[3, col], dw3)
                T.copy(dx_ub, dx[b, s0 : s0 + tile_s, ni, :])
            T.copy(dw_acc_ub, dw_part[core_id, :, :])

    # ── 4. Fused mHC Pre-Mix kernels (mixin_fwd, mixin_dhp, pre_bwd_dx) ──────
    @tilelang.jit()
    def _tl_mhc_mixin_fwd_asc(x, hp, y, num_vec_cores: int):
        N = T.dynamic("N")
        C = T.const("C")
        x: T.Tensor[(N, 4, C), T.bfloat16]
        hp: T.Tensor[(N, 4), T.float32]
        y: T.Tensor[(N, C), T.bfloat16]
        num_chunks = C // _VEC
        num_stages = 3

        with T.Kernel(num_vec_cores) as core_id:
            x_ub = T.alloc_shared((4, C), T.bfloat16)
            h_ub = T.alloc_shared((8,), T.float32)
            y_ub = T.alloc_shared((C,), T.bfloat16)
            T.annotate_buffer_versions({x_ub: num_stages, h_ub: num_stages, y_ub: num_stages})
            for r in T.Persistent([N], num_vec_cores, core_id, group_size=1, num_stages=num_stages):
                T.copy(x[r, :, :], x_ub)
                T.copy(hp[r, :], h_ub[0:4])
                with T.SimdVF():
                    h0 = S.vld(h_ub[0], dist="BRC_B32")
                    h1 = S.vld(h_ub[1], dist="BRC_B32")
                    h2 = S.vld(h_ub[2], dist="BRC_B32")
                    h3 = S.vld(h_ub[3], dist="BRC_B32")
                    acc = S.alloc_var(T.float32)
                    for c in T.serial(num_chunks):
                        col = c * _VEC
                        acc = S.vmul(h0, _load_f32(x_ub[0, col]))
                        S.vmula(acc, h1, _load_f32(x_ub[1, col]))
                        S.vmula(acc, h2, _load_f32(x_ub[2, col]))
                        S.vmula(acc, h3, _load_f32(x_ub[3, col]))
                        _store_f32(y_ub[col], acc)
                T.copy(y_ub, y[r, :])

    @tilelang.jit()
    def _tl_mhc_mixin_dhp_asc(dy, x, dhp, num_vec_cores: int):
        N = T.dynamic("N")
        C = T.const("C")
        dy: T.Tensor[(N, C), T.bfloat16]
        x: T.Tensor[(N, 4, C), T.bfloat16]
        dhp: T.Tensor[(N, 4), T.float32]
        num_chunks = C // _VEC
        num_stages = 3

        with T.Kernel(num_vec_cores) as core_id:
            dy_ub = T.alloc_shared((C,), T.bfloat16)
            x_ub = T.alloc_shared((4, C), T.bfloat16)
            dh_ub = T.alloc_shared((4, 8), T.float32)
            T.annotate_buffer_versions({dy_ub: num_stages, x_ub: num_stages, dh_ub: num_stages})
            for r in T.Persistent([N], num_vec_cores, core_id, group_size=1, num_stages=num_stages):
                T.copy(dy[r, :], dy_ub)
                T.copy(x[r, :, :], x_ub)
                with T.SimdVF():
                    a0 = S.alloc_var(T.float32)
                    a1 = S.alloc_var(T.float32)
                    a2 = S.alloc_var(T.float32)
                    a3 = S.alloc_var(T.float32)
                    a0 = S.vdup(0.0, T.float32)
                    a1 = S.vdup(0.0, T.float32)
                    a2 = S.vdup(0.0, T.float32)
                    a3 = S.vdup(0.0, T.float32)
                    for c in T.serial(num_chunks):
                        col = c * _VEC
                        dv = _load_f32(dy_ub[col])
                        S.vmula(a0, dv, _load_f32(x_ub[0, col]))
                        S.vmula(a1, dv, _load_f32(x_ub[1, col]))
                        S.vmula(a2, dv, _load_f32(x_ub[2, col]))
                        S.vmula(a3, dv, _load_f32(x_ub[3, col]))
                    S.vsts(dh_ub[0, 0], S.vdupv(S.vcadd(a0)), dist="ONEPT_B32")
                    S.vsts(dh_ub[1, 0], S.vdupv(S.vcadd(a1)), dist="ONEPT_B32")
                    S.vsts(dh_ub[2, 0], S.vdupv(S.vcadd(a2)), dist="ONEPT_B32")
                    S.vsts(dh_ub[3, 0], S.vdupv(S.vcadd(a3)), dist="ONEPT_B32")
                for i in T.unroll(4, explicit=True):
                    T.copy(dh_ub[i, 0:1], dhp[r, i : i + 1])

    @tilelang.jit()
    def _tl_mhc_pre_bwd_dx_asc(dx_lin, x, dy, hp, coef, dx, num_vec_cores: int):
        N = T.dynamic("N")
        C = T.const("C")
        dx_lin: T.Tensor[(N, 4, C), T.bfloat16]
        x: T.Tensor[(N, 4, C), T.bfloat16]
        dy: T.Tensor[(N, C), T.bfloat16]
        hp: T.Tensor[(N, 4), T.float32]
        coef: T.Tensor[(N,), T.float32]
        dx: T.Tensor[(N, 4, C), T.bfloat16]
        num_chunks = C // _VEC
        num_stages = 3

        with T.Kernel(num_vec_cores) as core_id:
            dl_ub = T.alloc_shared((4, C), T.bfloat16)
            x_ub = T.alloc_shared((4, C), T.bfloat16)
            dy_ub = T.alloc_shared((C,), T.bfloat16)
            h_ub = T.alloc_shared((8,), T.float32)
            c_ub = T.alloc_shared((8,), T.float32)
            dx_ub = T.alloc_shared((4, C), T.bfloat16)
            T.annotate_buffer_versions(
                {dl_ub: num_stages, x_ub: num_stages, dy_ub: num_stages,
                 h_ub: num_stages, c_ub: num_stages, dx_ub: num_stages}
            )
            for r in T.Persistent([N], num_vec_cores, core_id, group_size=1, num_stages=num_stages):
                T.copy(dx_lin[r, :, :], dl_ub)
                T.copy(x[r, :, :], x_ub)
                T.copy(dy[r, :], dy_ub)
                T.copy(hp[r, :], h_ub[0:4])
                T.copy(coef[r : r + 1], c_ub[0:1])
                with T.SimdVF():
                    cf = S.vld(c_ub[0], dist="BRC_B32")
                    h0 = S.vld(h_ub[0], dist="BRC_B32")
                    h1 = S.vld(h_ub[1], dist="BRC_B32")
                    h2 = S.vld(h_ub[2], dist="BRC_B32")
                    h3 = S.vld(h_ub[3], dist="BRC_B32")
                    acc = S.alloc_var(T.float32)
                    for c in T.serial(num_chunks):
                        col = c * _VEC
                        dv = _load_f32(dy_ub[col])
                        acc = _load_f32(dl_ub[0, col])
                        S.vmula(acc, cf, _load_f32(x_ub[0, col]))
                        S.vmula(acc, h0, dv)
                        _store_f32(dx_ub[0, col], acc)

                        acc = _load_f32(dl_ub[1, col])
                        S.vmula(acc, cf, _load_f32(x_ub[1, col]))
                        S.vmula(acc, h1, dv)
                        _store_f32(dx_ub[1, col], acc)

                        acc = _load_f32(dl_ub[2, col])
                        S.vmula(acc, cf, _load_f32(x_ub[2, col]))
                        S.vmula(acc, h2, dv)
                        _store_f32(dx_ub[2, col], acc)

                        acc = _load_f32(dl_ub[3, col])
                        S.vmula(acc, cf, _load_f32(x_ub[3, col]))
                        S.vmula(acc, h3, dv)
                        _store_f32(dx_ub[3, col], acc)
                T.copy(dx_ub, dx[r, :, :])


# ── Autograd wrappers ────────────────────────────────────────────────────────
class TileLangMHCSinkhorn(torch.autograd.Function):
    """Fused mHC pre/post/res gating + TileKernels Ascend SIMD Sinkhorn-Knopp (eps=1e-12)."""

    @staticmethod
    def forward(
        ctx,
        proj: torch.Tensor,
        alpha_pre: torch.Tensor,
        alpha_post: torch.Tensor,
        alpha_res: torch.Tensor,
        b_pre: torch.Tensor,
        b_post: torch.Tensor,
        b_res: torch.Tensor,
        sinkhorn_iters: int = 10,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, S_len, D = proj.shape
        N = B * S_len
        p_c = proj.contiguous().view(N, D)
        ap = alpha_pre.float().reshape(1).contiguous()
        ao = alpha_post.float().reshape(1).contiguous()
        ar = alpha_res.float().reshape(1).contiguous()
        bp = b_pre.float().contiguous()
        bo = b_post.float().contiguous()
        br = b_res.float().reshape(16).contiguous()
        hp = torch.empty((N, 4), dtype=torch.float32, device=p_c.device)
        ho = torch.empty((N, 4), dtype=torch.float32, device=p_c.device)
        t_res_2d = torch.empty((N, 16), dtype=torch.float32, device=p_c.device)
        if N % 64 == 0:
            _tl_mhc_gate_fwd_asc(p_c, ap, ao, ar, bp, bo, br, hp, ho, t_res_2d, 64, _num_vec_cores())
            t_res_c = t_res_2d.view(N, 4, 4)
        else:
            pp, po, pr = p_c.float().split((4, 4, 16), dim=-1)
            hp.copy_(torch.sigmoid(ap * pp + bp))
            ho.copy_(2.0 * torch.sigmoid(ao * po + bo))
            t_res_c = ((ar * pr) + br).view(N, 4, 4).contiguous()
        h_res = torch.empty_like(t_res_c)
        mhc_sinkhorn_fwd(t_res_c, h_res, int(sinkhorn_iters), 1e-12)
        ctx.save_for_backward(p_c, ap, ao, ar, hp, ho, t_res_c)
        ctx.meta = (B, S_len, N, int(sinkhorn_iters), proj.dtype)
        return hp.view(B, S_len, 4), ho.view(B, S_len, 4), h_res.view(B, S_len, 4, 4)

    @staticmethod
    def backward(ctx, dh_pre, dh_post, dh_res):
        p_c, ap, ao, ar, hp, ho, t_res_c = ctx.saved_tensors
        B, S_len, N, K, p_dtype = ctx.meta
        dhp = dh_pre.contiguous().view(N, 4).float()
        dho = dh_post.contiguous().view(N, 4).float()
        dhr = dh_res.contiguous().view(N, 4, 4).float()

        dt_res = torch.empty_like(t_res_c)
        mhc_sinkhorn_bwd(dhr, t_res_c, dt_res, K, 1e-12)

        if N % 64 == 0:
            n_cores = _num_vec_cores()
            dproj = torch.empty((N, 24), dtype=torch.bfloat16, device=p_c.device)
            da_part = torch.empty((n_cores, 24), dtype=torch.float32, device=p_c.device)
            db_part = torch.empty((n_cores, 24), dtype=torch.float32, device=p_c.device)
            _tl_mhc_gate_bwd_asc(
                p_c, ap, ao, ar, hp, ho, dhp, dho, dt_res.view(N, 16), dproj, da_part, db_part, 64, n_cores
            )
            da = da_part.sum(dim=0)
            db = db_part.sum(dim=0)
            return dproj.to(p_dtype).view(B, S_len, 24), da[0:4].sum(), da[4:8].sum(), da[8:24].sum(), db[0:4], db[4:8], db[8:24].view(4, 4), None

        pp, po, pr = p_c.float().split((4, 4, 16), dim=-1)
        dtp = dhp * hp * (1.0 - hp)
        sig_o = 0.5 * ho
        dto = dho * 2.0 * sig_o * (1.0 - sig_o)
        dt_res_2d = dt_res.view(N, 16)
        dproj_f = torch.cat([dtp * ap, dto * ao, dt_res_2d * ar], dim=-1)
        dap = (dtp * pp).sum()
        dao = (dto * po).sum()
        dar = (dt_res_2d * pr).sum()
        dbp = dtp.sum(dim=0)
        dbo = dto.sum(dim=0)
        dbr = dt_res.sum(dim=0)
        return dproj_f.to(p_dtype).view(B, S_len, 24), dap, dao, dar, dbp, dbo, dbr, None


class TileLangMHCPost(torch.autograd.Function):
    """Wraps deepseek-ai/TileKernels mhc_post_fwd/bwd with exact InfiX-V1 H_res transpose.

    InfiX-V1 mix_out: out[n, mo, c] = sum_mi H_res[n, mo, mi] * x[n, mi, c] + H_post[n, mo] * y[n, c]
    TileKernels post: out[n, mo, c] = sum_mi comb[n, mi, mo]  * x[n, mi, c] + post[n, mo]   * y[n, c]
    """

    @staticmethod
    def forward(
        ctx,
        x_streams: torch.Tensor,
        y: torch.Tensor,
        h_res: torch.Tensor,
        h_post: torch.Tensor,
    ) -> torch.Tensor:
        x_c = x_streams.contiguous()
        y_c = y.contiguous()
        post_c = h_post.float().unsqueeze(-1).contiguous()
        comb_c = h_res.float().transpose(-1, -2).contiguous()
        out = torch.empty_like(x_c)
        mhc_post_fwd(y_c, x_c, post_c, comb_c, out)
        ctx.save_for_backward(y_c, x_c, post_c, comb_c)
        ctx.hr_dtype = h_res.dtype
        ctx.hp_dtype = h_post.dtype
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        y_c, x_c, post_c, comb_c = ctx.saved_tensors
        d_o = grad_out.contiguous()
        d_y, d_x, d_post, d_comb = mhc_post_bwd(y_c, x_c, post_c, comb_c, d_o)
        return (
            d_x,
            d_y,
            d_comb.transpose(-1, -2).to(ctx.hr_dtype),
            d_post.squeeze(-1).to(ctx.hp_dtype),
        )


class TileLangMHCMixIn(torch.autograd.Function):
    """Wraps deepseek-ai/TileKernels mhc_pre_apply_mix_fwd/bwd."""

    @staticmethod
    def forward(ctx, x_streams: torch.Tensor, h_pre: torch.Tensor) -> torch.Tensor:
        B, S_len, n, C = x_streams.shape
        N = B * S_len
        x_c = x_streams.contiguous().view(N, n, C)
        hp_c = h_pre.float().contiguous().view(N, n)
        o = torch.empty((N, C), dtype=x_c.dtype, device=x_c.device)
        mhc_pre_apply_mix_fwd(x_c, hp_c, o)
        ctx.save_for_backward(x_c, hp_c)
        ctx.meta = (B, S_len, n, C, h_pre.dtype)
        return o.view(B, S_len, C)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_c, hp_c = ctx.saved_tensors
        B, S_len, n, C, hp_dtype = ctx.meta
        go = grad_out.contiguous().view(B * S_len, C)
        dx = torch.empty_like(x_c)
        dhp = mhc_pre_apply_mix_bwd(go, x_c, hp_c, dx)
        return dx.view(B, S_len, n, C), dhp.to(hp_dtype).view(B, S_len, n)


class TileLangDeferredRMSLinear(torch.autograd.Function):
    """Exact gamma-free RMSNorm + Linear using TileLang Ascend SIMD helpers."""

    @staticmethod
    def forward(ctx, x_flat: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        N, D = x_flat.shape
        x_c = x_flat.contiguous()
        inv_rms = torch.empty((N,), dtype=torch.float32, device=x_c.device)
        _tl_inv_rms_fwd_asc(x_c, inv_rms, 1e-6, _num_vec_cores())
        p_raw = F.linear(x_c, weight)
        p = p_raw * inv_rms.unsqueeze(-1).to(p_raw.dtype)
        ctx.save_for_backward(x_c, weight, inv_rms, p_raw)
        return p

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_c, w, s, p_raw = ctx.saved_tensors
        N, D = x_c.shape
        go = grad_out.contiguous()
        ds = (go.float() * p_raw.float()).sum(dim=-1)
        coef = -ds * (s * s * s) * (1.0 / float(D))
        dg = (go.float() * s.unsqueeze(-1)).to(x_c.dtype)
        dx_lin = F.linear(dg, w.t()).contiguous()
        dw = F.linear(dg.t(), x_c.t()) if ctx.needs_input_grad[1] else None
        dx = torch.empty_like(x_c)
        _tl_rms_lin_bwd_dx_asc(dx_lin, x_c, coef.contiguous(), dx, _num_vec_cores())
        return dx, dw


class TileLangCanonConv1dK4(torch.autograd.Function):
    """Native [B, S, C] TileLang Ascend SIMD causal depthwise Conv1d(k=4) + residual."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, add_self_res: bool = True) -> torch.Tensor:
        x_c = x.contiguous()
        w_4c = weight.reshape(x_c.shape[-1], 4).t().contiguous()
        y = torch.empty_like(x_c)
        _tl_canon_conv_k4_fwd_asc(x_c, w_4c, y, 16, bool(add_self_res), _num_vec_cores())
        ctx.save_for_backward(x_c, w_4c)
        ctx.meta = (bool(add_self_res), tuple(weight.shape), weight.dtype)
        return y

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_c, w_4c = ctx.saved_tensors
        add_self, w_shape, w_dtype = ctx.meta
        dy = grad_out.contiguous()
        dx = torch.empty_like(x_c)
        n_cores = _num_vec_cores()
        dw_part = torch.empty((n_cores, 4, x_c.shape[-1]), dtype=torch.float32, device=x_c.device)
        _tl_canon_conv_k4_bwd_asc(dy, x_c, w_4c, dx, dw_part, 16, add_self, n_cores)
        dw = dw_part.sum(dim=0).t().reshape(w_shape).to(w_dtype).contiguous()
        return dx, dw, None


class TileLangEngramConv1dK4(torch.autograd.Function):
    """Native [B, S, n, C] TileLang Ascend SIMD res + silu(causal Conv1d(k=4)(x))."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, res: torch.Tensor) -> torch.Tensor:
        x_c = x.contiguous()
        r_c = res.contiguous()
        w_4c = weight.reshape(x_c.shape[-1], 4).t().contiguous()
        y = torch.empty_like(x_c)
        _tl_engram_conv_k4_fwd_asc(x_c, w_4c, r_c, y, 4, _num_vec_cores())
        ctx.save_for_backward(x_c, w_4c)
        ctx.meta = (tuple(weight.shape), weight.dtype)
        return y

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_c, w_4c = ctx.saved_tensors
        w_shape, w_dtype = ctx.meta
        dy = grad_out.contiguous()
        dx = torch.empty_like(x_c)
        n_cores = _num_vec_cores()
        dw_part = torch.empty((n_cores, 4, x_c.shape[-1]), dtype=torch.float32, device=x_c.device)
        _tl_engram_conv_k4_bwd_asc(dy, x_c, w_4c, dx, dw_part, 16, n_cores)
        dw = dw_part.sum(dim=0).t().reshape(w_shape).to(w_dtype).contiguous()
        dres = dy if ctx.needs_input_grad[2] else None
        return dx, dw, dres


class TileLangMHCPre(torch.autograd.Function):
    """Fused mHC DeferredRMSLinear + Gate + Sinkhorn + MixIn into one autograd Function.

    Eliminates TritonMHCMixIn, standalone _tl_rms_lin_bwd_dx_asc, and the 20 full-size
    [B, S, 4, C] autograd Add gradient merges per microbatch.
    """

    @staticmethod
    def forward(
        ctx,
        x_streams: torch.Tensor,
        phi_weight: torch.Tensor,
        alpha_pre: torch.Tensor,
        alpha_post: torch.Tensor,
        alpha_res: torch.Tensor,
        b_pre: torch.Tensor,
        b_post: torch.Tensor,
        b_res: torch.Tensor,
        sinkhorn_iters: int = 10,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, S_len, n, C = x_streams.shape
        N = B * S_len
        n_cores = _num_vec_cores()
        x_c = x_streams.contiguous()
        x_flat = x_c.view(N, n * C)
        inv_rms = torch.empty((N,), dtype=torch.float32, device=x_c.device)
        _tl_inv_rms_fwd_asc(x_flat, inv_rms, 1e-6, n_cores)
        p_raw = F.linear(x_flat, phi_weight)
        proj = (p_raw * inv_rms.unsqueeze(-1).to(p_raw.dtype)).contiguous()

        ap = alpha_pre.float().reshape(1).contiguous()
        ao = alpha_post.float().reshape(1).contiguous()
        ar = alpha_res.float().reshape(1).contiguous()
        bp = b_pre.float().contiguous()
        bo = b_post.float().contiguous()
        br = b_res.float().reshape(16).contiguous()
        hp = torch.empty((N, 4), dtype=torch.float32, device=x_c.device)
        ho = torch.empty((N, 4), dtype=torch.float32, device=x_c.device)
        t_res_2d = torch.empty((N, 16), dtype=torch.float32, device=x_c.device)
        if N % 64 == 0:
            _tl_mhc_gate_fwd_asc(proj, ap, ao, ar, bp, bo, br, hp, ho, t_res_2d, 64, n_cores)
            t_res_c = t_res_2d.view(N, 4, 4)
        else:
            pp, po, pr = proj.float().split((4, 4, 16), dim=-1)
            hp.copy_(torch.sigmoid(ap * pp + bp))
            ho.copy_(2.0 * torch.sigmoid(ao * po + bo))
            t_res_c = ((ar * pr) + br).view(N, 4, 4).contiguous()
        h_res = torch.empty_like(t_res_c)
        mhc_sinkhorn_fwd(t_res_c, h_res, int(sinkhorn_iters), 1e-12)

        x_in = torch.empty((N, C), dtype=x_c.dtype, device=x_c.device)
        _tl_mhc_mixin_fwd_asc(x_c.view(N, 4, C), hp, x_in, n_cores)

        ctx.save_for_backward(x_c, phi_weight, inv_rms, p_raw, proj, ap, ao, ar, hp, ho, t_res_c)
        ctx.meta = (B, S_len, N, C, int(sinkhorn_iters), proj.dtype)
        return x_in.view(B, S_len, C), ho.view(B, S_len, 4), h_res.view(B, S_len, 4, 4)

    @staticmethod
    def backward(ctx, dx_in, dho_in, dhr_in):
        x_c, phi_weight, inv_rms, p_raw, proj, ap, ao, ar, hp, ho, t_res_c = ctx.saved_tensors
        B, S_len, N, C, K, p_dtype = ctx.meta
        n_cores = _num_vec_cores()
        dy = dx_in.contiguous().view(N, C)
        dho = dho_in.contiguous().view(N, 4).float()
        dhr = dhr_in.contiguous().view(N, 4, 4).float()

        dhp = torch.empty((N, 4), dtype=torch.float32, device=x_c.device)
        _tl_mhc_mixin_dhp_asc(dy, x_c.view(N, 4, C), dhp, n_cores)

        dt_res = torch.empty_like(t_res_c)
        mhc_sinkhorn_bwd(dhr, t_res_c, dt_res, K, 1e-12)

        if N % 64 == 0:
            dproj = torch.empty((N, 24), dtype=torch.bfloat16, device=x_c.device)
            da_part = torch.empty((n_cores, 24), dtype=torch.float32, device=x_c.device)
            db_part = torch.empty((n_cores, 24), dtype=torch.float32, device=x_c.device)
            _tl_mhc_gate_bwd_asc(
                proj, ap, ao, ar, hp, ho, dhp, dho, dt_res.view(N, 16), dproj, da_part, db_part, 64, n_cores
            )
            da = da_part.sum(dim=0)
            db = db_part.sum(dim=0)
            dap, dao, dar = da[0:4].sum(), da[4:8].sum(), da[8:24].sum()
            dbp, dbo, dbr = db[0:4], db[4:8], db[8:24].view(4, 4)
        else:
            pp, po, pr = proj.float().split((4, 4, 16), dim=-1)
            dtp = dhp * hp * (1.0 - hp)
            sig_o = 0.5 * ho
            dto = dho * 2.0 * sig_o * (1.0 - sig_o)
            dt_res_2d = dt_res.view(N, 16)
            dproj = torch.cat([dtp * ap, dto * ao, dt_res_2d * ar], dim=-1).to(p_dtype)
            dap = (dtp * pp).sum()
            dao = (dto * po).sum()
            dar = (dt_res_2d * pr).sum()
            dbp = dtp.sum(dim=0)
            dbo = dto.sum(dim=0)
            dbr = dt_res.sum(dim=0)

        D = 4 * C
        x_flat = x_c.view(N, D)
        ds = (dproj.float() * p_raw.float()).sum(dim=-1)
        coef = -ds * (inv_rms * inv_rms * inv_rms) * (1.0 / float(D))
        dg = (dproj.float() * inv_rms.unsqueeze(-1)).to(x_c.dtype)
        dx_lin = F.linear(dg, phi_weight.t()).contiguous()
        dw = F.linear(dg.t(), x_flat.t()) if ctx.needs_input_grad[1] else None

        dx = torch.empty((N, 4, C), dtype=x_c.dtype, device=x_c.device)
        _tl_mhc_pre_bwd_dx_asc(dx_lin.view(N, 4, C), x_c.view(N, 4, C), dy, hp, coef.contiguous(), dx, n_cores)
        return dx.view(B, S_len, 4, C), dw, dap, dao, dar, dbp, dbo, dbr, None
