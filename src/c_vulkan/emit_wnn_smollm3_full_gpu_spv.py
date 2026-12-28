#!/usr/bin/env python3
"""
Standalone SPIR-V 1.0 Assembler for Full All-On-GPU SmolLM3 & SmolLM2 Inference
===============================================================================
Emits 12 SPIR-V 1.0 compute kernels (head_dim=128 & head_dim=64) sharing a
unified 3-binding descriptor layout:
  binding 0 : uint  state_u32[]  (quantized activations + packed 4x INT8 KV cache)
  binding 1 : uint  model_u32[]  (readonly weight shards in VRAM)
  binding 2 : float state_f32[]  (activations, norms, cos/sin, kv scales, CBA, logits)

Kernels:
  1.  wnn_full_matmul_spv           : Coalesced INT8 matrix-matrix (batch 1..8)
  2.  wnn_full_matmul_prefill_spv   : Shared-memory 16x4 tiled INT8 prefill GEMM (batch 1..64, 8x weight reuse)
  3.  wnn_full_rmsnorm_quant_spv    : Fused optional residual + RMSNorm + AbsMax + INT32 quant
  4.  wnn_full_swiglu_quant_spv     : Fused SiLU*up + AbsMax + INT32 quant
  5.  wnn_full_rope_kv_store_spv    : Split-half RoPE (Q/K) + 4x INT8 KV pack (head_dim=128)
  6.  wnn_full_flash_attn_split_spv : Split-KV FlashAttention Full & CBA (head_dim=128)
  7.  wnn_full_attn_reduce_quant_spv: Log-sum-exp Split-KV merge + quant (head_dim=128)
  8.  wnn_full_cba_accum_batch_spv  : Register-resident batch CBA accum/commit (head_dim=128)
  9.  wnn_hd64_rope_kv_store_spv    : Split-half RoPE (Q/K) + 4x INT8 KV pack (head_dim=64)
  10. wnn_hd64_flash_attn_split_spv : Split-KV FlashAttention Full & CBA (head_dim=64)
  11. wnn_hd64_attn_reduce_quant_spv: Log-sum-exp Split-KV merge + quant (head_dim=64)
  12. wnn_hd64_cba_accum_batch_spv  : Register-resident batch CBA accum/commit (head_dim=64)

Outputs: wnn_smollm3_full_gpu_spv.h (zero external glslang dependency)
"""

import struct
from pathlib import Path

# GLSL.std.450 extended instruction opcodes
GLSL_ROUND_EVEN = 2
GLSL_FABS = 4
GLSL_EXP = 27
GLSL_INV_SQRT = 32
GLSL_FMIN = 37
GLSL_FMAX = 40
GLSL_SCLAMP = 45


class SpvModule:
    def __init__(self, n_push_consts: int = 16):
        self.next_id = 1
        self.caps = []
        self.exts = []
        self.entry = []
        self.exec_modes = []
        self.decs = []
        self.types = []
        self.globals = []
        self.body = []
        self.n_pc = n_push_consts

    def nid(self) -> int:
        i = self.next_id
        self.next_id += 1
        return i

    @staticmethod
    def _str_words(s: str) -> list[int]:
        b = s.encode("utf-8") + b"\x00"
        while len(b) % 4 != 0:
            b += b"\x00"
        return list(struct.unpack(f"<{len(b)//4}I", b))

    @staticmethod
    def _op(opcode: int, *words: int) -> list[int]:
        return [((1 + len(words)) << 16) | opcode, *words]

    def init_common(self, local_x: int = 64, shared_arrays: list[tuple[str, str, int]] | None = None):
        # Opcodes
        self.OpCapability = 17
        self.OpExtInstImport = 11
        self.OpExtInst = 12
        self.OpMemoryModel = 14
        self.OpEntryPoint = 15
        self.OpExecutionMode = 16
        self.OpDecorate = 71
        self.OpMemberDecorate = 72
        self.OpTypeVoid = 19
        self.OpTypeBool = 20
        self.OpTypeInt = 21
        self.OpTypeFloat = 22
        self.OpTypeVector = 23
        self.OpTypeArray = 28
        self.OpTypeRuntimeArray = 29
        self.OpTypeStruct = 30
        self.OpTypePointer = 32
        self.OpTypeFunction = 33
        self.OpConstant = 43
        self.OpVariable = 59
        self.OpFunction = 54
        self.OpFunctionEnd = 56
        self.OpLabel = 248
        self.OpBranch = 249
        self.OpBranchConditional = 250
        self.OpLoopMerge = 246
        self.OpSelectionMerge = 247
        self.OpReturn = 253
        self.OpAccessChain = 65
        self.OpLoad = 61
        self.OpStore = 62
        self.OpPhi = 245
        self.OpSelect = 169
        self.OpBitcast = 124
        self.OpConvertSToF = 111
        self.OpConvertFToS = 110
        self.OpConvertUToF = 112
        self.OpIAdd = 128
        self.OpISub = 130
        self.OpFAdd = 129
        self.OpFSub = 131
        self.OpIMul = 132
        self.OpFMul = 133
        self.OpFDiv = 136
        self.OpUDiv = 134
        self.OpUMod = 138
        self.OpShiftRightLogical = 194
        self.OpShiftLeftLogical = 196
        self.OpBitwiseAnd = 199
        self.OpBitwiseOr = 197
        self.OpBitFieldSExtract = 202
        self.OpIEqual = 170
        self.OpINotEqual = 171
        self.OpULessThan = 176
        self.OpUGreaterThan = 172
        self.OpUGreaterThanEqual = 174
        self.OpFOrdLessThan = 184
        self.OpFOrdGreaterThan = 186
        self.OpFNegate = 127
        self.OpLogicalOr = 166
        self.OpControlBarrier = 224

        self.SC_Input = 1
        self.SC_Uniform = 2
        self.SC_Workgroup = 4
        self.SC_Function = 7
        self.SC_PushConstant = 9

        DecBlock = 2
        DecBufferBlock = 3
        DecArrayStride = 6
        DecBuiltIn = 11
        DecNonWritable = 24
        DecBinding = 33
        DecDescriptorSet = 34
        DecOffset = 35

        self.main_fn = self.nid()
        self.void_t = self.nid()
        self.bool_t = self.nid()
        self.u32_t = self.nid()
        self.i32_t = self.nid()
        self.f32_t = self.nid()
        self.v3u32_t = self.nid()
        self.fn_t = self.nid()

        self.caps += self._op(self.OpCapability, 1)
        self.glsl_ext = self.nid()
        self.exts += self._op(self.OpExtInstImport, self.glsl_ext, *self._str_words("GLSL.std.450"))
        self.mem_model = self._op(self.OpMemoryModel, 0, 1)

        self.v_wg_id = self.nid()
        self.v_lid_id = self.nid()
        self.entry += self._op(self.OpEntryPoint, 5, self.main_fn, *self._str_words("main"), self.v_wg_id, self.v_lid_id)
        self.exec_modes += self._op(self.OpExecutionMode, self.main_fn, 17, local_x, 1, 1)

        self.decs += self._op(self.OpDecorate, self.v_wg_id, DecBuiltIn, 26)
        self.decs += self._op(self.OpDecorate, self.v_lid_id, DecBuiltIn, 27)

        # Types
        self.types += self._op(self.OpTypeVoid, self.void_t)
        self.types += self._op(self.OpTypeBool, self.bool_t)
        self.types += self._op(self.OpTypeInt, self.u32_t, 32, 0)
        self.types += self._op(self.OpTypeInt, self.i32_t, 32, 1)
        self.types += self._op(self.OpTypeFloat, self.f32_t, 32)
        self.types += self._op(self.OpTypeVector, self.v3u32_t, self.u32_t, 3)
        self.types += self._op(self.OpTypeFunction, self.fn_t, self.void_t)

        # Common constants cache
        self.consts = {}
        self.rt_u32 = self.nid()
        self.rt_f32 = self.nid()
        self.st_su32 = self.nid()
        self.st_mod = self.nid()
        self.st_sf32 = self.nid()
        self.st_pc = self.nid()

        self.p_su32 = self.nid(); self.p_mod = self.nid(); self.p_sf32 = self.nid(); self.p_pc = self.nid()
        self.v_su32 = self.nid(); self.v_mod = self.nid(); self.v_sf32 = self.nid(); self.v_pc = self.nid()

        self.p_uni_u32 = self.nid(); self.p_uni_f32 = self.nid(); self.p_pc_u32 = self.nid()
        self.p_in_v3 = self.nid(); self.p_in_u32 = self.nid()

        for rt, st, var, bind, ro in [
            (self.rt_u32, self.st_su32, self.v_su32, 0, False),
            (self.rt_u32 if False else self.rt_u32, self.st_mod, self.v_mod, 1, True),
            (self.rt_f32, self.st_sf32, self.v_sf32, 2, False),
        ]:
            pass

        self.decs += self._op(self.OpDecorate, self.rt_u32, DecArrayStride, 4)
        self.decs += self._op(self.OpDecorate, self.rt_f32, DecArrayStride, 4)

        # Binding 0: state_u32 (RW)
        self.decs += self._op(self.OpDecorate, self.st_su32, DecBufferBlock)
        self.decs += self._op(self.OpMemberDecorate, self.st_su32, 0, DecOffset, 0)
        self.decs += self._op(self.OpDecorate, self.v_su32, DecDescriptorSet, 0)
        self.decs += self._op(self.OpDecorate, self.v_su32, DecBinding, 0)

        # Binding 1: model_u32 (RO)
        self.decs += self._op(self.OpDecorate, self.st_mod, DecBufferBlock)
        self.decs += self._op(self.OpMemberDecorate, self.st_mod, 0, DecOffset, 0)
        self.decs += self._op(self.OpMemberDecorate, self.st_mod, 0, DecNonWritable)
        self.decs += self._op(self.OpDecorate, self.v_mod, DecDescriptorSet, 0)
        self.decs += self._op(self.OpDecorate, self.v_mod, DecBinding, 1)

        # Binding 2: state_f32 (RW)
        self.decs += self._op(self.OpDecorate, self.st_sf32, DecBufferBlock)
        self.decs += self. _op(self.OpMemberDecorate, self.st_sf32, 0, DecOffset, 0)
        self.decs += self._op(self.OpDecorate, self.v_sf32, DecDescriptorSet, 0)
        self.decs += self._op(self.OpDecorate, self.v_sf32, DecBinding, 2)

        # Push constants
        self.decs += self._op(self.OpDecorate, self.st_pc, DecBlock)
        for m in range(self.n_pc):
            self.decs += self._op(self.OpMemberDecorate, self.st_pc, m, DecOffset, m * 4)

        self.types += self._op(self.OpTypeRuntimeArray, self.rt_u32, self.u32_t)
        self.types += self._op(self.OpTypeRuntimeArray, self.rt_f32, self.f32_t)
        self.types += self._op(self.OpTypeStruct, self.st_su32, self.rt_u32)
        self.types += self._op(self.OpTypeStruct, self.st_mod, self.rt_u32)
        self.types += self._op(self.OpTypeStruct, self.st_sf32, self.rt_f32)
        self.types += self._op(self.OpTypeStruct, self.st_pc, *([self.u32_t] * self.n_pc))

        self.types += self._op(self.OpTypePointer, self.p_su32, self.SC_Uniform, self.st_su32)
        self.types += self._op(self.OpTypePointer, self.p_mod, self.SC_Uniform, self.st_mod)
        self.types += self._op(self.OpTypePointer, self.p_sf32, self.SC_Uniform, self.st_sf32)
        self.types += self._op(self.OpTypePointer, self.p_pc, self.SC_PushConstant, self.st_pc)

        self.types += self._op(self.OpTypePointer, self.p_uni_u32, self.SC_Uniform, self.u32_t)
        self.types += self. _op(self.OpTypePointer, self.p_uni_f32, self.SC_Uniform, self.f32_t)
        self.types += self._op(self.OpTypePointer, self.p_pc_u32, self.SC_PushConstant, self.u32_t)
        self.types += self._op(self.OpTypePointer, self.p_in_v3, self.SC_Input, self.v3u32_t)
        self.types += self._op(self.OpTypePointer, self.p_in_u32, self.SC_Input, self.u32_t)

        self.globals += self._op(self.OpVariable, self.p_su32, self.v_su32, self.SC_Uniform)
        self.globals += self._op(self.OpVariable, self.p_mod, self.v_mod, self.SC_Uniform)
        self.globals += self._op(self.OpVariable, self.p_sf32, self.v_sf32, self.SC_Uniform)
        self.globals += self._op(self.OpVariable, self.p_pc, self.v_pc, self.SC_PushConstant)
        self.globals += self._op(self.OpVariable, self.p_in_v3, self.v_wg_id, self.SC_Input)
        self.globals += self._op(self.OpVariable, self.p_in_v3, self.v_lid_id, self.SC_Input)

        self.p_wg_i32 = self.nid(); self.p_wg_f32 = self.nid()
        self.types += self._op(self.OpTypePointer, self.p_wg_i32, self.SC_Workgroup, self.i32_t)
        self.types += self._op(self.OpTypePointer, self.p_wg_f32, self.SC_Workgroup, self.f32_t)

        self.wg_vars = {}
        if shared_arrays:
            for name, etype, count in shared_arrays:
                arr_t = self.nid(); p_arr = self.nid(); v_arr = self.nid()
                cnt_id = self.c_u32(count)
                base_ty = self.i32_t if etype == "i32" else self.f32_t
                self.types += self._op(self.OpTypeArray, arr_t, base_ty, cnt_id)
                self.types += self._op(self.OpTypePointer, p_arr, self.SC_Workgroup, arr_t)
                self.globals += self._op(self.OpVariable, p_arr, v_arr, self.SC_Workgroup)
                self.wg_vars[name] = v_arr

    def c_u32(self, val: int) -> int:
        key = ("u32", int(val) & 0xFFFFFFFF)
        if key not in self.consts:
            cid = self.nid()
            self.types += self._op(self.OpConstant, self.u32_t, cid, key[1])
            self.consts[key] = cid
        return self.consts[key]

    def c_i32(self, val: int) -> int:
        key = ("i32", int(val))
        if key not in self.consts:
            cid = self.nid()
            self.types += self._op(self.OpConstant, self.i32_t, cid, int(val) & 0xFFFFFFFF)
            self.consts[key] = cid
        return self.consts[key]

    def c_f32(self, val: float) -> int:
        bits = struct.unpack("<I", struct.pack("<f", float(val)))[0]
        key = ("f32", bits)
        if key not in self.consts:
            cid = self.nid()
            self.types += self._op(self.OpConstant, self.f32_t, cid, bits)
            self.consts[key] = cid
        return self.consts[key]

    def load_pc(self, idx: int) -> int:
        p = self.nid(); v = self.nid()
        self.body += self._op(self.OpAccessChain, self.p_pc_u32, p, self.v_pc, self.c_u32(idx))
        self.body += self._op(self.OpLoad, self.u32_t, v, p)
        return v

    def load_wg(self, axis: int = 0) -> int:
        p = self.nid(); v = self.nid()
        self.body += self._op(self.OpAccessChain, self.p_in_u32, p, self.v_wg_id, self.c_u32(axis))
        self.body += self._op(self.OpLoad, self.u32_t, v, p)
        return v

    def load_lid(self) -> int:
        p = self.nid(); v = self.nid()
        self.body += self._op(self.OpAccessChain, self.p_in_u32, p, self.v_lid_id, self.c_u32(0))
        self.body += self._op(self.OpLoad, self.u32_t, v, p)
        return v

    def load_su32(self, idx: int) -> int:
        p = self.nid(); v = self.nid()
        self.body += self._op(self.OpAccessChain, self.p_uni_u32, p, self.v_su32, self.c_u32(0), idx)
        self.body += self._op(self.OpLoad, self.u32_t, v, p)
        return v

    def load_si32(self, idx: int) -> int:
        u = self.load_su32(idx)
        i = self.nid()
        self.body += self._op(self.OpBitcast, self.i32_t, i, u)
        return i

    def store_su32(self, idx: int, val_u32: int):
        p = self.nid()
        self.body += self._op(self.OpAccessChain, self.p_uni_u32, p, self.v_su32, self.c_u32(0), idx)
        self.body += self._op(self.OpStore, p, val_u32)

    def store_si32(self, idx: int, val_i32: int):
        u = self.nid()
        self.body += self._op(self.OpBitcast, self.u32_t, u, val_i32)
        self.store_su32(idx, u)

    def load_mod(self, idx: int) -> int:
        p = self.nid(); v = self.nid()
        self.body += self._op(self.OpAccessChain, self.p_uni_u32, p, self.v_mod, self.c_u32(0), idx)
        self.body += self._op(self.OpLoad, self.u32_t, v, p)
        return v

    def load_f32(self, idx: int) -> int:
        p = self.nid(); v = self.nid()
        self.body += self._op(self.OpAccessChain, self.p_uni_f32, p, self.v_sf32, self.c_u32(0), idx)
        self.body += self._op(self.OpLoad, self.f32_t, v, p)
        return v

    def store_f32(self, idx: int, val_f32: int):
        p = self.nid()
        self.body += self._op(self.OpAccessChain, self.p_uni_f32, p, self.v_sf32, self.c_u32(0), idx)
        self.body += self._op(self.OpStore, p, val_f32)

    def load_wg_f32(self, name: str, idx: int) -> int:
        p = self.nid(); v = self.nid()
        self.body += self._op(self.OpAccessChain, self.p_wg_f32, p, self.wg_vars[name], idx)
        self.body += self._op(self.OpLoad, self.f32_t, v, p)
        return v

    def store_wg_f32(self, name: str, idx: int, val: int):
        p = self.nid()
        self.body += self._op(self.OpAccessChain, self.p_wg_f32, p, self.wg_vars[name], idx)
        self.body += self._op(self.OpStore, p, val)

    def load_wg_i32(self, name: str, idx: int) -> int:
        p = self.nid(); v = self.nid()
        self.body += self._op(self.OpAccessChain, self.p_wg_i32, p, self.wg_vars[name], idx)
        self.body += self._op(self.OpLoad, self.i32_t, v, p)
        return v

    def store_wg_i32(self, name: str, idx: int, val: int):
        p = self.nid()
        self.body += self._op(self.OpAccessChain, self.p_wg_i32, p, self.wg_vars[name], idx)
        self.body += self._op(self.OpStore, p, val)

    def uadd(self, a, b): r = self.nid(); self.body += self._op(self.OpIAdd, self.u32_t, r, a, b); return r
    def usub(self, a, b): r = self.nid(); self.body += self._op(self.OpISub, self.u32_t, r, a, b); return r
    def umul(self, a, b): r = self.nid(); self.body += self._op(self.OpIMul, self.u32_t, r, a, b); return r
    def udiv(self, a, b): r = self.nid(); self.body += self._op(self.OpUDiv, self.u32_t, r, a, b); return r
    def umod(self, a, b): r = self.nid(); self.body += self._op(self.OpUMod, self.u32_t, r, a, b); return r
    def ushr(self, a, b): r = self.nid(); self.body += self._op(self.OpShiftRightLogical, self.u32_t, r, a, b); return r
    def ushl(self, a, b): r = self.nid(); self.body += self._op(self.OpShiftLeftLogical, self.u32_t, r, a, b); return r
    def uand(self, a, b): r = self.nid(); self.body += self._op(self.OpBitwiseAnd, self.u32_t, r, a, b); return r
    def uor(self, a, b):  r = self.nid(); self.body += self._op(self.OpBitwiseOr, self.u32_t, r, a, b); return r
    def iadd(self, a, b): r = self.nid(); self.body += self._op(self.OpIAdd, self.i32_t, r, a, b); return r
    def imul(self, a, b): r = self.nid(); self.body += self._op(self.OpIMul, self.i32_t, r, a, b); return r
    def fadd(self, a, b): r = self.nid(); self.body += self._op(self.OpFAdd, self.f32_t, r, a, b); return r
    def fsub(self, a, b): r = self.nid(); self.body += self._op(self.OpFSub, self.f32_t, r, a, b); return r
    def fmul(self, a, b): r = self.nid(); self.body += self._op(self.OpFMul, self.f32_t, r, a, b); return r
    def fdiv(self, a, b): r = self.nid(); self.body += self._op(self.OpFDiv, self.f32_t, r, a, b); return r
    def fneg(self, a):    r = self.nid(); self.body += self._op(self.OpFNegate, self.f32_t, r, a); return r
    def s2f(self, a):     r = self.nid(); self.body += self._op(self.OpConvertSToF, self.f32_t, r, a); return r
    def f2s(self, a):     r = self.nid(); self.body += self._op(self.OpConvertFToS, self.i32_t, r, a); return r
    def u2f(self, a):     r = self.nid(); self.body += self._op(self.OpConvertUToF, self.f32_t, r, a); return r
    def u2f_bits(self, a): r = self.nid(); self.body += self._op(self.OpBitcast, self.f32_t, r, a); return r
    def f2u_bits(self, a): r = self.nid(); self.body += self._op(self.OpBitcast, self.u32_t, r, a); return r
    def u2i_bits(self, a): r = self.nid(); self.body += self._op(self.OpBitcast, self.i32_t, r, a); return r
    def sext8(self, ip, off): r = self.nid(); self.body += self._op(self.OpBitFieldSExtract, self.i32_t, r, ip, off, self.c_i32(8)); return r
    def ext(self, op, *args): r = self.nid(); self.body += self._op(self.OpExtInst, self.f32_t, r, self.glsl_ext, op, *args); return r
    def ext_i(self, op, *args): r = self.nid(); self.body += self._op(self.OpExtInst, self.i32_t, r, self.glsl_ext, op, *args); return r

    def barrier(self):
        self.body += self._op(self.OpControlBarrier, self.c_u32(2), self.c_u32(2), self.c_u32(264))

    def emit_for_u32(self, pred_lbl, init_val, step_val, limit_val, body_fn, exit_lbl):
        hdr = self.nid(); l_body = self.nid(); l_cont = self.nid()
        phi = self.nid(); nxt = self.nid(); cmp_i = self.nid()
        self.body += self._op(self.OpBranch, hdr)
        self.body += self._op(self.OpLabel, hdr)
        self.body += self._op(self.OpPhi, self.u32_t, phi, init_val, pred_lbl, nxt, l_cont)
        self.body += self._op(self.OpULessThan, self.bool_t, cmp_i, phi, limit_val)
        self.body += self._op(self.OpLoopMerge, exit_lbl, l_cont, 0)
        self.body += self._op(self.OpBranchConditional, cmp_i, l_body, exit_lbl)
        self.body += self._op(self.OpLabel, l_body)
        body_fn(l_body, phi)
        self.body += self._op(self.OpBranch, l_cont)
        self.body += self._op(self.OpLabel, l_cont)
        self.body += self._op(self.OpIAdd, self.u32_t, nxt, phi, step_val)
        self.body += self._op(self.OpBranch, hdr)

    def emit_reduce_f32(self, pred_lbl, wg_name: str, lid: int, init_s: int, is_max: bool, exit_lbl):
        """Tree reduction over 2*init_s floats in wg_name using sum or fmax."""
        hdr = self.nid(); l_body = self.nid(); l_if = self.nid(); l_merge = self.nid(); l_cont = self.nid()
        s_phi = self.nid(); s_nxt = self.nid(); cmp_s = self.nid(); cmp_lid = self.nid()
        self.body += self._op(self.OpBranch, hdr)
        self.body += self._op(self.OpLabel, hdr)
        self.body += self._op(self.OpPhi, self.u32_t, s_phi, self.c_u32(init_s), pred_lbl, s_nxt, l_cont)
        self.body += self._op(self.OpUGreaterThan, self.bool_t, cmp_s, s_phi, self.c_u32(0))
        self.body += self._op(self.OpLoopMerge, exit_lbl, l_cont, 0)
        self.body += self._op(self.OpBranchConditional, cmp_s, l_body, exit_lbl)
        self.body += self._op(self.OpLabel, l_body)
        self.body += self._op(self.OpULessThan, self.bool_t, cmp_lid, lid, s_phi)
        self.body += self._op(self.OpSelectionMerge, l_merge, 0)
        self.body += self._op(self.OpBranchConditional, cmp_lid, l_if, l_merge)
        self.body += self._op(self.OpLabel, l_if)
        ls = self.uadd(lid, s_phi)
        v0 = self.load_wg_f32(wg_name, lid)
        v1 = self.load_wg_f32(wg_name, ls)
        res = self.ext(GLSL_FMAX, v0, v1) if is_max else self.fadd(v0, v1)
        self.store_wg_f32(wg_name, lid, res)
        self.body += self._op(self.OpBranch, l_merge)
        self.body += self._op(self.OpLabel, l_merge)
        self.barrier()
        self.body += self._op(self.OpBranch, l_cont)
        self.body += self._op(self.OpLabel, l_cont)
        self.body += self._op(self.OpShiftRightLogical, self.u32_t, s_nxt, s_phi, self.c_u32(1))
        self.body += self._op(self.OpBranch, hdr)

    def emit_reduce64_f32(self, pred_lbl, wg_name: str, lid: int, is_max: bool, exit_lbl):
        self.emit_reduce_f32(pred_lbl, wg_name, lid, 32, is_max, exit_lbl)

    def emit_reduce32_f32(self, pred_lbl, wg_name: str, lid: int, exit_lbl):
        self.emit_reduce_f32(pred_lbl, wg_name, lid, 16, False, exit_lbl)

    def build(self) -> bytes:
        header = [0x07230203, 0x00010000, 0x000D000B, self.next_id, 0]
        words = header + self.caps + self.exts + self.mem_model + self.entry + self.exec_modes + self.decs + self.types + self.globals + self.body
        return struct.pack(f"<{len(words)}I", *words)


# -------------------------------------------------------------------------
# 1. Batched MatMul (max_batch_k = 8 decode / 32 prefill, state_u32 -> state_f32)
#    PushConsts: u0=n_in, u1=n_out, u2=w_u32, u3=a_u32, u4=y_off,
#                u5=batch_k, u6=x_stride, u7=y_stride, u8=x_base_u32
# -------------------------------------------------------------------------
def build_matmul_batch(max_batch_k: int = 8) -> bytes:
    m = SpvModule()
    m.init_common(64, [("sdata", "i32", 64 * max_batch_k)])
    arr_t = m.nid(); p_fn_arr = m.nid(); p_fn_i32 = m.nid()
    m.types += m._op(m.OpTypeArray, arr_t, m.i32_t, m.c_u32(max_batch_k))
    m.types += m._op(m.OpTypePointer, p_fn_arr, m.SC_Function, arr_t)
    m.types += m._op(m.OpTypePointer, p_fn_i32, m.SC_Function, m.i32_t)

    lbl_entry = m.nid(); lbl_act = m.nid(); lbl_k_exit = m.nid()
    lbl_sd_done = m.nid(); lbl_red_hdr = m.nid(); lbl_red_body = m.nid()
    lbl_red_if = m.nid(); lbl_red_if_done = m.nid(); lbl_red_merge = m.nid()
    lbl_red_cont = m.nid(); lbl_red_exit = m.nid(); lbl_w0 = m.nid(); lbl_w0_done = m.nid(); lbl_end = m.nid()

    b = m.body
    b += m._op(m.OpFunction, m.void_t, m.main_fn, 0, m.fn_t)
    b += m._op(m.OpLabel, lbl_entry)
    acc_var = m.nid()
    b += m._op(m.OpVariable, p_fn_arr, acc_var, m.SC_Function)

    j = m.load_wg(0); n_out = m.load_pc(1); cmp_lt = m.nid()
    b += m._op(m.OpULessThan, m.bool_t, cmp_lt, j, n_out)
    b += m._op(m.OpSelectionMerge, lbl_end, 0)
    b += m._op(m.OpBranchConditional, cmp_lt, lbl_act, lbl_end)

    b += m._op(m.OpLabel, lbl_act)
    for bi in range(max_batch_k):
        pa = m.nid()
        b += m._op(m.OpAccessChain, p_fn_i32, pa, acc_var, m.c_u32(bi))
        b += m._op(m.OpStore, pa, m.c_i32(0))

    lid = m.load_lid()
    n_in = m.load_pc(0); w_off = m.load_pc(2); batch_k = m.load_pc(5)
    x_stride = m.load_pc(6); y_stride = m.load_pc(7); x_base = m.load_pc(8)
    k_words = m.ushr(n_in, m.c_u32(2))
    row_u32 = m.uadd(w_off, m.umul(j, k_words))

    def emit_b_loop(pred_lbl, count_val, body_fn, exit_lbl):
        m.emit_for_u32(pred_lbl, m.c_u32(0), m.c_u32(1), count_val, body_fn, exit_lbl)

    def k_body(klbl, k_phi):
        ip = m.u2i_bits(m.load_mod(m.uadd(row_u32, k_phi)))
        xb0 = m.uadd(x_base, m.ushl(k_phi, m.c_u32(2)))
        w0 = m.sext8(ip, m.c_i32(0)); w1 = m.sext8(ip, m.c_i32(8))
        w2 = m.sext8(ip, m.c_i32(16)); w3 = m.sext8(ip, m.c_i32(24))
        done_b = m.nid()

        def inner_b(_, bi):
            xb = m.uadd(m.umul(bi, x_stride), xb0)
            pa = m.nid(); cur = m.nid()
            b.extend(m._op(m.OpAccessChain, p_fn_i32, pa, acc_var, bi))
            b.extend(m._op(m.OpLoad, m.i32_t, cur, pa))
            for wv, off in [(w0, 0), (w1, 1), (w2, 2), (w3, 3)]:
                xi = xb if off == 0 else m.uadd(xb, m.c_u32(off))
                cur = m.iadd(cur, m.imul(wv, m.load_si32(xi)))
            b.extend(m._op(m.OpStore, pa, cur))

        emit_b_loop(klbl, batch_k, inner_b, done_b)
        b.extend(m._op(m.OpLabel, done_b))

    m.emit_for_u32(lbl_act, lid, m.c_u32(64), k_words, k_body, lbl_k_exit)

    b += m._op(m.OpLabel, lbl_k_exit)
    def st_sd(_, bi):
        sd_idx = m.uadd(m.umul(bi, m.c_u32(64)), lid)
        pa = m.nid(); av = m.nid()
        b.extend(m._op(m.OpAccessChain, p_fn_i32, pa, acc_var, bi))
        b.extend(m._op(m.OpLoad, m.i32_t, av, pa))
        m.store_wg_i32("sdata", sd_idx, av)

    emit_b_loop(lbl_k_exit, batch_k, st_sd, lbl_sd_done)
    b += m._op(m.OpLabel, lbl_sd_done)
    m.barrier()
    b += m._op(m.OpBranch, lbl_red_hdr)

    s_phi = m.nid(); s_nxt = m.nid(); cmp_s = m.nid(); cmp_lid = m.nid()
    b += m._op(m.OpLabel, lbl_red_hdr)
    b += m._op(m.OpPhi, m.u32_t, s_phi, m.c_u32(32), lbl_sd_done, s_nxt, lbl_red_cont)
    b += m._op(m.OpUGreaterThan, m.bool_t, cmp_s, s_phi, m.c_u32(0))
    b += m._op(m.OpLoopMerge, lbl_red_exit, lbl_red_cont, 0)
    b += m._op(m.OpBranchConditional, cmp_s, lbl_red_body, lbl_red_exit)
    b += m._op(m.OpLabel, lbl_red_body)
    b += m._op(m.OpULessThan, m.bool_t, cmp_lid, lid, s_phi)
    b += m._op(m.OpSelectionMerge, lbl_red_merge, 0)
    b += m._op(m.OpBranchConditional, cmp_lid, lbl_red_if, lbl_red_merge)
    b += m._op(m.OpLabel, lbl_red_if)

    def red_b(_, bi):
        base = m.uadd(m.umul(bi, m.c_u32(64)), lid)
        bs = m.uadd(base, s_phi)
        m.store_wg_i32("sdata", base, m.iadd(m.load_wg_i32("sdata", base), m.load_wg_i32("sdata", bs)))

    emit_b_loop(lbl_red_if, batch_k, red_b, lbl_red_if_done)
    b += m._op(m.OpLabel, lbl_red_if_done)
    b += m._op(m.OpBranch, lbl_red_merge)
    b += m._op(m.OpLabel, lbl_red_merge)
    m.barrier()
    b += m._op(m.OpBranch, lbl_red_cont)
    b += m._op(m.OpLabel, lbl_red_cont)
    b += m._op(m.OpShiftRightLogical, m.u32_t, s_nxt, s_phi, m.c_u32(1))
    b += m._op(m.OpBranch, lbl_red_hdr)

    b += m._op(m.OpLabel, lbl_red_exit)
    cmp_z = m.nid()
    b += m._op(m.OpULessThan, m.bool_t, cmp_z, lid, m.c_u32(1))
    b += m._op(m.OpSelectionMerge, lbl_end, 0)
    b += m._op(m.OpBranchConditional, cmp_z, lbl_w0, lbl_end)

    b += m._op(m.OpLabel, lbl_w0)
    f_al = m.u2f_bits(m.load_mod(m.uadd(m.load_pc(3), j)))
    y_base0 = m.uadd(m.load_pc(4), j)

    def wr_b(_, bi):
        inv_idx = m.uadd(x_base, m.uadd(m.umul(bi, x_stride), n_in))
        f_inv = m.u2f_bits(m.load_su32(inv_idx))
        f_sd0 = m.s2f(m.load_wg_i32("sdata", m.umul(bi, m.c_u32(64))))
        out_v = m.fmul(f_sd0, m.fmul(f_al, f_inv))
        m.store_f32(m.uadd(y_base0, m.umul(bi, y_stride)), out_v)

    emit_b_loop(lbl_w0, batch_k, wr_b, lbl_w0_done)
    b += m._op(m.OpLabel, lbl_w0_done)
    b += m._op(m.OpBranch, lbl_end)

    b += m._op(m.OpLabel, lbl_end)
    b += m._op(m.OpReturn)
    b += m._op(m.OpFunctionEnd)
    return m.build()


# -------------------------------------------------------------------------
# 1b. Shared-Memory 16x4 Tiled Prefill GEMM (batch_k = 1..64, zero array spills)
#     Stages 64 u32 weight words in shared sw[64], processes 4x16 token lanes
#     via scalar register accumulators acc0..acc3, 1 barrier reduction at end.
#     Dispatch: (n_out, 1, 1), local_size_x = 64
#     PushConsts: u0=n_in, u1=n_out, u2=w_u32, u3=a_u32, u4=y_off,
#                 u5=batch_k, u6=x_stride, u7=y_stride, u8=x_base_u32
# -------------------------------------------------------------------------
def build_matmul_prefill64() -> bytes:
    m = SpvModule()
    m.init_common(64, [("sw", "i32", 64), ("sred", "i32", 256)])
    p_fn_i32 = m.nid()
    m.types += m._op(m.OpTypePointer, p_fn_i32, m.SC_Function, m.i32_t)

    lbl_entry = m.nid(); lbl_act = m.nid(); lbl_k_exit = m.nid()
    lbl_wr = m.nid(); lbl_wr_done = m.nid(); lbl_end = m.nid()

    b = m.body
    b += m._op(m.OpFunction, m.void_t, m.main_fn, 0, m.fn_t)
    b += m._op(m.OpLabel, lbl_entry)

    v_accs = [m.nid(), m.nid(), m.nid(), m.nid()]
    for va in v_accs:
        b += m._op(m.OpVariable, p_fn_i32, va, m.SC_Function)

    j = m.load_wg(0); n_out = m.load_pc(1); cmp_lt = m.nid()
    b += m._op(m.OpULessThan, m.bool_t, cmp_lt, j, n_out)
    b += m._op(m.OpSelectionMerge, lbl_end, 0)
    b += m._op(m.OpBranchConditional, cmp_lt, lbl_act, lbl_end)

    b += m._op(m.OpLabel, lbl_act)
    for va in v_accs:
        b += m._op(m.OpStore, va, m.c_i32(0))

    lid = m.load_lid()
    b_slot = m.uand(lid, m.c_u32(15))
    k_slot = m.ushr(lid, m.c_u32(4))

    n_in = m.load_pc(0); w_off = m.load_pc(2); batch_k = m.load_pc(5)
    x_stride = m.load_pc(6); y_stride = m.load_pc(7); x_base = m.load_pc(8)
    k_words = m.ushr(n_in, m.c_u32(2))
    row_u32 = m.uadd(w_off, m.umul(j, k_words))

    b_idx = [b_slot if lane == 0 else m.uadd(b_slot, m.c_u32(16 * lane)) for lane in range(4)]
    xb_bases = [m.uadd(x_base, m.umul(bi, x_stride)) for bi in b_idx]
    has_b = []
    for bi in b_idx:
        cb = m.nid()
        b += m._op(m.OpULessThan, m.bool_t, cb, bi, batch_k)
        has_b.append(cb)

    def tile_body(_, k_base):
        l_ld = m.nid(); l_ld_done = m.nid(); l_kw_done = m.nid()
        k_idx = m.uadd(k_base, lid)
        cmp_ld = m.nid()
        b.extend(m._op(m.OpULessThan, m.bool_t, cmp_ld, k_idx, k_words))
        b.extend(m._op(m.OpSelectionMerge, l_ld_done, 0))
        b.extend(m._op(m.OpBranchConditional, cmp_ld, l_ld, l_ld_done))
        b.extend(m._op(m.OpLabel, l_ld))
        m.store_wg_i32("sw", lid, m.u2i_bits(m.load_mod(m.uadd(row_u32, k_idx))))
        b.extend(m._op(m.OpBranch, l_ld_done))
        b.extend(m._op(m.OpLabel, l_ld_done))
        m.barrier()

        diff = m.usub(k_words, k_base)
        cmp_gt64 = m.nid(); rem_k = m.nid()
        b.extend(m._op(m.OpUGreaterThan, m.bool_t, cmp_gt64, diff, m.c_u32(64)))
        b.extend(m._op(m.OpSelect, m.u32_t, rem_k, cmp_gt64, m.c_u32(64), diff))

        def kw_body(__, kw):
            ip = m.load_wg_i32("sw", kw)
            w0 = m.sext8(ip, m.c_i32(0)); w1 = m.sext8(ip, m.c_i32(8))
            w2 = m.sext8(ip, m.c_i32(16)); w3 = m.sext8(ip, m.c_i32(24))
            xk = m.ushl(m.uadd(k_base, kw), m.c_u32(2))
            for lane in range(4):
                l_on = m.nid(); l_next = m.nid()
                b.extend(m._op(m.OpSelectionMerge, l_next, 0))
                b.extend(m._op(m.OpBranchConditional, has_b[lane], l_on, l_next))
                b.extend(m._op(m.OpLabel, l_on))
                xi = m.uadd(xb_bases[lane], xk)
                cur = m.nid()
                b.extend(m._op(m.OpLoad, m.i32_t, cur, v_accs[lane]))
                for wv, off in [(w0, 0), (w1, 1), (w2, 2), (w3, 3)]:
                    xa = xi if off == 0 else m.uadd(xi, m.c_u32(off))
                    cur = m.iadd(cur, m.imul(wv, m.load_si32(xa)))
                b.extend(m._op(m.OpStore, v_accs[lane], cur))
                b.extend(m._op(m.OpBranch, l_next))
                b.extend(m._op(m.OpLabel, l_next))

        m.emit_for_u32(l_ld_done, k_slot, m.c_u32(4), rem_k, kw_body, l_kw_done)
        b.extend(m._op(m.OpLabel, l_kw_done))
        m.barrier()

    m.emit_for_u32(lbl_act, m.c_u32(0), m.c_u32(64), k_words, tile_body, lbl_k_exit)

    b += m._op(m.OpLabel, lbl_k_exit)
    for lane in range(4):
        l_st = m.nid(); l_st_done = m.nid()
        b += m._op(m.OpSelectionMerge, l_st_done, 0)
        b += m._op(m.OpBranchConditional, has_b[lane], l_st, l_st_done)
        b += m._op(m.OpLabel, l_st)
        av = m.nid(); b += m._op(m.OpLoad, m.i32_t, av, v_accs[lane])
        m.store_wg_i32("sred", m.uadd(m.ushl(b_idx[lane], m.c_u32(2)), k_slot), av)
        b += m._op(m.OpBranch, l_st_done)
        b += m._op(m.OpLabel, l_st_done)

    m.barrier()
    cmp_k0 = m.nid()
    b += m._op(m.OpIEqual, m.bool_t, cmp_k0, k_slot, m.c_u32(0))
    b += m._op(m.OpSelectionMerge, lbl_wr_done, 0)
    b += m._op(m.OpBranchConditional, cmp_k0, lbl_wr, lbl_wr_done)

    b += m._op(m.OpLabel, lbl_wr)
    f_al = m.u2f_bits(m.load_mod(m.uadd(m.load_pc(3), j)))
    y_base0 = m.uadd(m.load_pc(4), j)
    for lane in range(4):
        l_w = m.nid(); l_wd = m.nid()
        b += m._op(m.OpSelectionMerge, l_wd, 0)
        b += m._op(m.OpBranchConditional, has_b[lane], l_w, l_wd)
        b += m._op(m.OpLabel, l_w)
        rbase = m.ushl(b_idx[lane], m.c_u32(2))
        s0 = m.iadd(m.load_wg_i32("sred", rbase), m.load_wg_i32("sred", m.uadd(rbase, m.c_u32(1))))
        s1 = m.iadd(m.load_wg_i32("sred", m.uadd(rbase, m.c_u32(2))), m.load_wg_i32("sred", m.uadd(rbase, m.c_u32(3))))
        tot = m.iadd(s0, s1)
        f_inv = m.u2f_bits(m.load_su32(m.uadd(xb_bases[lane], n_in)))
        out_v = m.fmul(m.s2f(tot), m.fmul(f_al, f_inv))
        m.store_f32(m.uadd(y_base0, m.umul(b_idx[lane], y_stride)), out_v)
        b += m._op(m.OpBranch, l_wd)
        b += m._op(m.OpLabel, l_wd)
    b += m._op(m.OpBranch, lbl_wr_done)

    b += m._op(m.OpLabel, lbl_wr_done)
    b += m._op(m.OpBranch, lbl_end)

    b += m._op(m.OpLabel, lbl_end)
    b += m._op(m.OpReturn)
    b += m._op(m.OpFunctionEnd)
    return m.build()


# -------------------------------------------------------------------------
# 2. Fused Residual Add + RMSNorm + AbsMax + INT32 Quantize
#    Dispatch: (batch_k, 1, 1), local_size_x = 64
#    PushConsts: u0=size, u1=x_off, u2=res_off, u3=ln_off, u4=xb_off,
#                u5=xq_off, u6=x_stride, u7=do_res(0|1), u8=eps_bits
# -------------------------------------------------------------------------
def build_rmsnorm_quant() -> bytes:
    m = SpvModule()
    m.init_common(64, [("sf", "f32", 64)])
    lbl_entry = m.nid(); lbl_p1_exit = m.nid(); lbl_r1_done = m.nid()
    lbl_p2_exit = m.nid(); lbl_r2_done = m.nid(); lbl_p3_exit = m.nid(); lbl_end = m.nid()
    lbl_wr_scale = m.nid()

    b = m.body
    b += m._op(m.OpFunction, m.void_t, m.main_fn, 0, m.fn_t)
    b += m._op(m.OpLabel, lbl_entry)

    bi = m.load_wg(0); lid = m.load_lid()
    size = m.load_pc(0)
    x_b = m.uadd(m.load_pc(1), m.umul(bi, size))
    res_b = m.uadd(m.load_pc(2), m.umul(bi, size))
    ln_off = m.load_pc(3)
    xb_b = m.uadd(m.load_pc(4), m.umul(bi, size))
    xq_b = m.uadd(m.load_pc(5), m.umul(bi, m.load_pc(6)))
    do_res = m.load_pc(7)
    eps = m.u2f_bits(m.load_pc(8))
    c_zero_u = m.c_u32(0)
    cmp_res = m.nid()
    b += m._op(m.OpINotEqual, m.bool_t, cmp_res, do_res, c_zero_u)

    # Pass 1: optional res add + sum of squares -> sdata
    p1_hdr = m.nid(); p1_body = m.nid(); p1_cont = m.nid()
    p1_add = m.nid(); p1_noadd = m.nid(); p1_val = m.nid()
    i1 = m.nid(); ss_phi = m.nid(); ss_nxt = m.nid(); i1_nxt = m.nid(); cmp_i1 = m.nid()
    b += m._op(m.OpBranch, p1_hdr)
    b += m._op(m.OpLabel, p1_hdr)
    b += m._op(m.OpPhi, m.u32_t, i1, lid, lbl_entry, i1_nxt, p1_cont)
    b += m._op(m.OpPhi, m.f32_t, ss_phi, m.c_f32(0.0), lbl_entry, ss_nxt, p1_cont)
    b += m._op(m.OpULessThan, m.bool_t, cmp_i1, i1, size)
    b += m._op(m.OpLoopMerge, lbl_p1_exit, p1_cont, 0)
    b += m._op(m.OpBranchConditional, cmp_i1, p1_body, lbl_p1_exit)
    b += m._op(m.OpLabel, p1_body)
    xv = m.load_f32(m.uadd(x_b, i1))
    b += m._op(m.OpSelectionMerge, p1_val, 0)
    b += m._op(m.OpBranchConditional, cmp_res, p1_add, p1_noadd)
    b += m._op(m.OpLabel, p1_add)
    sumv = m.fadd(xv, m.load_f32(m.uadd(res_b, i1)))
    m.store_f32(m.uadd(x_b, i1), sumv)
    b += m._op(m.OpBranch, p1_val)
    b += m._op(m.OpLabel, p1_noadd)
    b += m._op(m.OpBranch, p1_val)
    b += m._op(m.OpLabel, p1_val)
    val1 = m.nid()
    b += m._op(m.OpPhi, m.f32_t, val1, sumv, p1_add, xv, p1_noadd)
    b += m._op(m.OpFAdd, m.f32_t, ss_nxt, ss_phi, m.fmul(val1, val1))
    b += m._op(m.OpBranch, p1_cont)
    b += m._op(m.OpLabel, p1_cont)
    b += m._op(m.OpIAdd, m.u32_t, i1_nxt, i1, m.c_u32(64))
    b += m._op(m.OpBranch, p1_hdr)

    b += m._op(m.OpLabel, lbl_p1_exit)
    m.store_wg_f32("sf", lid, ss_phi)
    m.barrier()
    m.emit_reduce64_f32(lbl_p1_exit, "sf", lid, False, lbl_r1_done)

    b += m._op(m.OpLabel, lbl_r1_done)
    rms_inv = m.ext(GLSL_INV_SQRT, m.fadd(m.fdiv(m.load_wg_f32("sf", c_zero_u), m.u2f(size)), eps))
    m.barrier() # wait before reusing sf for max_abs

    # Pass 2: normed = x[i] * rms_inv * ln_w[i]; xb[i] = normed; track max_abs
    p2_hdr = m.nid(); p2_body = m.nid(); p2_cont = m.nid()
    i2 = m.nid(); ma_phi = m.nid(); ma_nxt = m.nid(); i2_nxt = m.nid(); cmp_i2 = m.nid()
    b += m._op(m.OpBranch, p2_hdr)
    b += m._op(m.OpLabel, p2_hdr)
    b += m._op(m.OpPhi, m.u32_t, i2, lid, lbl_r1_done, i2_nxt, p2_cont)
    b += m._op(m.OpPhi, m.f32_t, ma_phi, m.c_f32(0.0), lbl_r1_done, ma_nxt, p2_cont)
    b += m._op(m.OpULessThan, m.bool_t, cmp_i2, i2, size)
    b += m._op(m.OpLoopMerge, lbl_p2_exit, p2_cont, 0)
    b += m._op(m.OpBranchConditional, cmp_i2, p2_body, lbl_p2_exit)
    b += m._op(m.OpLabel, p2_body)
    normed = m.fmul(m.fmul(m.load_f32(m.uadd(x_b, i2)), rms_inv), m.load_f32(m.uadd(ln_off, i2)))
    m.store_f32(m.uadd(xb_b, i2), normed)
    absv = m.ext(GLSL_FABS, normed)
    b += m._op(m.OpExtInst, m.f32_t, ma_nxt, m.glsl_ext, GLSL_FMAX, ma_phi, absv)
    b += m._op(m.OpBranch, p2_cont)
    b += m._op(m.OpLabel, p2_cont)
    b += m._op(m.OpIAdd, m.u32_t, i2_nxt, i2, m.c_u32(64))
    b += m._op(m.OpBranch, p2_hdr)

    b += m._op(m.OpLabel, lbl_p2_exit)
    m.store_wg_f32("sf", lid, ma_phi)
    m.barrier()
    m.emit_reduce64_f32(lbl_p2_exit, "sf", lid, True, lbl_r2_done)

    b += m._op(m.OpLabel, lbl_r2_done)
    max_abs = m.ext(GLSL_FMAX, m.load_wg_f32("sf", c_zero_u), m.c_f32(1e-8))
    x_scale = m.fdiv(m.c_f32(1024.0), max_abs)
    inv_sc = m.fdiv(max_abs, m.c_f32(1024.0))

    def p3_body(_, i3):
        q = m.f2s(m.ext(GLSL_ROUND_EVEN, m.fmul(m.load_f32(m.uadd(xb_b, i3)), x_scale)))
        m.store_si32(m.uadd(xq_b, i3), q)

    m.emit_for_u32(lbl_r2_done, lid, m.c_u32(64), size, p3_body, lbl_p3_exit)

    b += m._op(m.OpLabel, lbl_p3_exit)
    cmp_z = m.nid()
    b += m._op(m.OpULessThan, m.bool_t, cmp_z, lid, m.c_u32(1))
    b += m._op(m.OpSelectionMerge, lbl_end, 0)
    b += m._op(m.OpBranchConditional, cmp_z, lbl_wr_scale, lbl_end)
    b += m._op(m.OpLabel, lbl_wr_scale)
    m.store_su32(m.uadd(xq_b, size), m.f2u_bits(inv_sc))
    b += m._op(m.OpBranch, lbl_end)

    b += m._op(m.OpLabel, lbl_end)
    b += m._op(m.OpReturn)
    b += m._op(m.OpFunctionEnd)
    return m.build()


# -------------------------------------------------------------------------
# 3. Fused SwiGLU + AbsMax + INT32 Quantize
#    Dispatch: (batch_k, 1, 1), local_size_x = 64
#    PushConsts: u0=size, u1=hb_off, u2=hb2_off, u3=xq_off, u4=x_stride
# -------------------------------------------------------------------------
def build_swiglu_quant() -> bytes:
    m = SpvModule()
    m.init_common(64, [("sf", "f32", 64)])
    lbl_entry = m.nid(); lbl_p1_exit = m.nid(); lbl_r_done = m.nid()
    lbl_p2_exit = m.nid(); lbl_wr = m.nid(); lbl_end = m.nid()

    b = m.body
    b += m._op(m.OpFunction, m.void_t, m.main_fn, 0, m.fn_t)
    b += m._op(m.OpLabel, lbl_entry)
    bi = m.load_wg(0); lid = m.load_lid()
    size = m.load_pc(0)
    hb_b = m.uadd(m.load_pc(1), m.umul(bi, size))
    hb2_b = m.uadd(m.load_pc(2), m.umul(bi, size))
    xq_b = m.uadd(m.load_pc(3), m.umul(bi, m.load_pc(4)))

    p1_hdr = m.nid(); p1_body = m.nid(); p1_cont = m.nid()
    i1 = m.nid(); ma_phi = m.nid(); ma_nxt = m.nid(); i1_nxt = m.nid(); cmp_i1 = m.nid()
    b += m._op(m.OpBranch, p1_hdr)
    b += m._op(m.OpLabel, p1_hdr)
    b += m._op(m.OpPhi, m.u32_t, i1, lid, lbl_entry, i1_nxt, p1_cont)
    b += m._op(m.OpPhi, m.f32_t, ma_phi, m.c_f32(0.0), lbl_entry, ma_nxt, p1_cont)
    b += m._op(m.OpULessThan, m.bool_t, cmp_i1, i1, size)
    b += m._op(m.OpLoopMerge, lbl_p1_exit, p1_cont, 0)
    b += m._op(m.OpBranchConditional, cmp_i1, p1_body, lbl_p1_exit)
    b += m._op(m.OpLabel, p1_body)
    g = m.load_f32(m.uadd(hb_b, i1))
    u = m.load_f32(m.uadd(hb2_b, i1))
    ng = m.ext(GLSL_FMIN, m.fneg(g), m.c_f32(80.0))
    sig_denom = m.fadd(m.c_f32(1.0), m.ext(GLSL_EXP, ng))
    sw = m.fmul(m.fdiv(g, sig_denom), u)
    m.store_f32(m.uadd(hb_b, i1), sw)
    b += m._op(m.OpExtInst, m.f32_t, ma_nxt, m.glsl_ext, GLSL_FMAX, ma_phi, m.ext(GLSL_FABS, sw))
    b += m._op(m.OpBranch, p1_cont)
    b += m._op(m.OpLabel, p1_cont)
    b += m._op(m.OpIAdd, m.u32_t, i1_nxt, i1, m.c_u32(64))
    b += m._op(m.OpBranch, p1_hdr)

    b += m._op(m.OpLabel, lbl_p1_exit)
    m.store_wg_f32("sf", lid, ma_phi)
    m.barrier()
    m.emit_reduce64_f32(lbl_p1_exit, "sf", lid, True, lbl_r_done)

    b += m._op(m.OpLabel, lbl_r_done)
    max_abs = m.ext(GLSL_FMAX, m.load_wg_f32("sf", m.c_u32(0)), m.c_f32(1e-8))
    x_scale = m.fdiv(m.c_f32(1024.0), max_abs)
    inv_sc = m.fdiv(max_abs, m.c_f32(1024.0))

    def p2_body(_, i2):
        q = m.f2s(m.ext(GLSL_ROUND_EVEN, m.fmul(m.load_f32(m.uadd(hb_b, i2)), x_scale)))
        m.store_si32(m.uadd(xq_b, i2), q)

    m.emit_for_u32(lbl_r_done, lid, m.c_u32(64), size, p2_body, lbl_p2_exit)

    b += m._op(m.OpLabel, lbl_p2_exit)
    cmp_z = m.nid()
    b += m._op(m.OpULessThan, m.bool_t, cmp_z, lid, m.c_u32(1))
    b += m._op(m.OpSelectionMerge, lbl_end, 0)
    b += m._op(m.OpBranchConditional, cmp_z, lbl_wr, lbl_end)
    b += m._op(m.OpLabel, lbl_wr)
    m.store_su32(m.uadd(xq_b, size), m.f2u_bits(inv_sc))
    b += m._op(m.OpBranch, lbl_end)

    b += m._op(m.OpLabel, lbl_end)
    b += m._op(m.OpReturn)
    b += m._op(m.OpFunctionEnd)
    return m.build()


# -------------------------------------------------------------------------
# 4. Split-Half RoPE (Q/K) + Packed 4x INT8 TurboQuant KV Store
#    Dispatch: (n_heads, batch_k, 1), local_size_x = 64 (for head_dim=128)
#    PushConsts: u0=n_heads, u1=n_kv_heads, u2=head_dim(128), u3=pos0,
#                u4=q_off, u5=k_off, u6=v_off, u7=cos_off, u8=sin_off,
#                u9=k_cache_layer_u32, u10=v_cache_layer_u32,
#                u11=k_sc_layer_f32, u12=v_sc_layer_f32, u13=use_rope
# -------------------------------------------------------------------------
def build_rope_kv_store(head_dim_const: int = 128) -> bytes:
    half_c = head_dim_const // 2
    words_c = head_dim_const // 4
    m = SpvModule()
    m.init_common(half_c, [("sf", "f32", half_c), ("sq", "i32", head_dim_const)])
    lbl_entry = m.nid(); lbl_qr = m.nid(); lbl_q_done = m.nid()
    lbl_kv = m.nid(); lbl_kr = m.nid(); lbl_k_done = m.nid()
    lbl_rk_done = m.nid(); lbl_pk_k = m.nid(); lbl_pk_k_done = m.nid()
    lbl_sc_k = m.nid(); lbl_v_start = m.nid(); lbl_rv_done = m.nid()
    lbl_pk_v = m.nid(); lbl_pk_v_done = m.nid(); lbl_sc_v = m.nid(); lbl_end = m.nid()

    b = m.body
    b += m._op(m.OpFunction, m.void_t, m.main_fn, 0, m.fn_t)
    b += m._op(m.OpLabel, lbl_entry)

    h = m.load_wg(0); bi = m.load_wg(1); lid = m.load_lid()
    n_heads = m.load_pc(0); n_kv_heads = m.load_pc(1); hd = m.load_pc(2); pos = m.uadd(m.load_pc(3), bi)
    half_hd = m.c_u32(half_c)
    dim = m.umul(n_heads, hd); kv_dim = m.umul(n_kv_heads, hd); kv_words = m.umul(n_kv_heads, m.c_u32(words_c))

    q_head_off = m.uadd(m.load_pc(4), m.uadd(m.umul(bi, dim), m.umul(h, hd)))
    q0 = m.load_f32(m.uadd(q_head_off, lid))
    q1 = m.load_f32(m.uadd(q_head_off, m.uadd(lid, half_hd)))

    cs_idx = m.uadd(m.umul(pos, half_hd), lid)
    cos_v = m.load_f32(m.uadd(m.load_pc(7), cs_idx))
    sin_v = m.load_f32(m.uadd(m.load_pc(8), cs_idx))
    cmp_rope = m.nid()
    b += m._op(m.OpINotEqual, m.bool_t, cmp_rope, m.load_pc(13), m.c_u32(0))

    b += m._op(m.OpSelectionMerge, lbl_q_done, 0)
    b += m._op(m.OpBranchConditional, cmp_rope, lbl_qr, lbl_q_done)
    b += m._op(m.OpLabel, lbl_qr)
    nq0 = m.fsub(m.fmul(q0, cos_v), m.fmul(q1, sin_v))
    nq1 = m.fadd(m.fmul(q0, sin_v), m.fmul(q1, cos_v))
    m.store_f32(m.uadd(q_head_off, lid), nq0)
    m.store_f32(m.uadd(q_head_off, m.uadd(lid, half_hd)), nq1)
    b += m._op(m.OpBranch, lbl_q_done)

    b += m._op(m.OpLabel, lbl_q_done)
    cmp_kv = m.nid()
    b += m._op(m.OpULessThan, m.bool_t, cmp_kv, h, n_kv_heads)
    b += m._op(m.OpSelectionMerge, lbl_end, 0)
    b += m._op(m.OpBranchConditional, cmp_kv, lbl_kv, lbl_end)

    # K head rotate (optional) + quantize + pack into k_cache_u32
    b += m._op(m.OpLabel, lbl_kv)
    k_head_off = m.uadd(m.load_pc(5), m.uadd(m.umul(bi, kv_dim), m.umul(h, hd)))
    k0_raw = m.load_f32(m.uadd(k_head_off, lid))
    k1_raw = m.load_f32(m.uadd(k_head_off, m.uadd(lid, half_hd)))
    b += m._op(m.OpSelectionMerge, lbl_k_done, 0)
    b += m._op(m.OpBranchConditional, cmp_rope, lbl_kr, lbl_k_done)
    b += m._op(m.OpLabel, lbl_kr)
    nk0 = m.fsub(m.fmul(k0_raw, cos_v), m.fmul(k1_raw, sin_v))
    nk1 = m.fadd(m.fmul(k0_raw, sin_v), m.fmul(k1_raw, cos_v))
    m.store_f32(m.uadd(k_head_off, lid), nk0)
    m.store_f32(m.uadd(k_head_off, m.uadd(lid, half_hd)), nk1)
    b += m._op(m.OpBranch, lbl_k_done)

    b += m._op(m.OpLabel, lbl_k_done)
    k0 = m.nid(); k1 = m.nid()
    b += m._op(m.OpPhi, m.f32_t, k0, nk0, lbl_kr, k0_raw, lbl_kv)
    b += m._op(m.OpPhi, m.f32_t, k1, nk1, lbl_kr, k1_raw, lbl_kv)
    m.store_wg_f32("sf", lid, m.ext(GLSL_FMAX, m.ext(GLSL_FABS, k0), m.ext(GLSL_FABS, k1)))
    m.barrier()
    m.emit_reduce_f32(lbl_k_done, "sf", lid, half_c // 2, True, lbl_rk_done)

    b += m._op(m.OpLabel, lbl_rk_done)
    k_sc = m.fdiv(m.ext(GLSL_FMAX, m.load_wg_f32("sf", m.c_u32(0)), m.c_f32(1e-8)), m.c_f32(7.0))
    k_inv = m.fdiv(m.c_f32(1.0), k_sc)
    qk0 = m.ext_i(GLSL_SCLAMP, m.f2s(m.ext(GLSL_ROUND_EVEN, m.fmul(k0, k_inv))), m.c_i32(-7), m.c_i32(7))
    qk1 = m.ext_i(GLSL_SCLAMP, m.f2s(m.ext(GLSL_ROUND_EVEN, m.fmul(k1, k_inv))), m.c_i32(-7), m.c_i32(7))
    m.store_wg_i32("sq", lid, qk0)
    m.store_wg_i32("sq", m.uadd(lid, half_hd), qk1)
    m.barrier()

    cmp_32 = m.nid()
    b += m._op(m.OpULessThan, m.bool_t, cmp_32, lid, m.c_u32(words_c))
    b += m._op(m.OpSelectionMerge, lbl_pk_k_done, 0)
    b += m._op(m.OpBranchConditional, cmp_32, lbl_pk_k, lbl_pk_k_done)
    b += m._op(m.OpLabel, lbl_pk_k)
    l4 = m.umul(lid, m.c_u32(4))
    ff = m.c_u32(0xFF)
    pk_w = m.c_u32(0)
    for off, sh in [(0, 0), (1, 8), (2, 16), (3, 24)]:
        idx_s = l4 if off == 0 else m.uadd(l4, m.c_u32(off))
        byte_u = m.uand(m.f2u_bits(m.load_wg_i32("sq", idx_s)), ff)
        part = byte_u if sh == 0 else m.ushl(byte_u, m.c_u32(sh))
        pk_w = part if off == 0 else m.uor(pk_w, part)
    k_dst_u32 = m.uadd(m.load_pc(9), m.uadd(m.umul(pos, kv_words), m.uadd(m.umul(h, m.c_u32(words_c)), lid)))
    m.store_su32(k_dst_u32, pk_w)
    cmp_z0 = m.nid()
    lbl_write_ksc = m.nid()
    b += m._op(m.OpULessThan, m.bool_t, cmp_z0, lid, m.c_u32(1))
    b += m._op(m.OpSelectionMerge, lbl_sc_k, 0)
    b += m._op(m.OpBranchConditional, cmp_z0, lbl_write_ksc, lbl_sc_k)
    b += m._op(m.OpLabel, lbl_write_ksc)
    k_sc_dst = m.uadd(m.load_pc(11), m.uadd(m.umul(pos, n_kv_heads), h))
    m.store_f32(k_sc_dst, k_sc)
    b += m._op(m.OpBranch, lbl_sc_k)
    b += m._op(m.OpLabel, lbl_sc_k)
    b += m._op(m.OpBranch, lbl_pk_k_done)

    # V head quantize + pack into v_cache_u32
    b += m._op(m.OpLabel, lbl_pk_k_done)
    m.barrier()
    b += m._op(m.OpBranch, lbl_v_start)
    b += m._op(m.OpLabel, lbl_v_start)
    v_head_off = m.uadd(m.load_pc(6), m.uadd(m.umul(bi, kv_dim), m.umul(h, hd)))
    v0 = m.load_f32(m.uadd(v_head_off, lid))
    v1 = m.load_f32(m.uadd(v_head_off, m.uadd(lid, half_hd)))
    m.store_wg_f32("sf", lid, m.ext(GLSL_FMAX, m.ext(GLSL_FABS, v0), m.ext(GLSL_FABS, v1)))
    m.barrier()
    m.emit_reduce_f32(lbl_v_start, "sf", lid, half_c // 2, True, lbl_rv_done)

    b += m._op(m.OpLabel, lbl_rv_done)
    v_sc = m.fdiv(m.ext(GLSL_FMAX, m.load_wg_f32("sf", m.c_u32(0)), m.c_f32(1e-8)), m.c_f32(7.0))
    v_inv = m.fdiv(m.c_f32(1.0), v_sc)
    qv0 = m.ext_i(GLSL_SCLAMP, m.f2s(m.ext(GLSL_ROUND_EVEN, m.fmul(v0, v_inv))), m.c_i32(-7), m.c_i32(7))
    qv1 = m.ext_i(GLSL_SCLAMP, m.f2s(m.ext(GLSL_ROUND_EVEN, m.fmul(v1, v_inv))), m.c_i32(-7), m.c_i32(7))
    m.store_wg_i32("sq", lid, qv0)
    m.store_wg_i32("sq", m.uadd(lid, half_hd), qv1)
    m.barrier()

    b += m._op(m.OpSelectionMerge, lbl_pk_v_done, 0)
    b += m._op(m.OpBranchConditional, cmp_32, lbl_pk_v, lbl_pk_v_done)
    b += m._op(m.OpLabel, lbl_pk_v)
    pk_vw = m.c_u32(0)
    for off, sh in [(0, 0), (1, 8), (2, 16), (3, 24)]:
        idx_s = l4 if off == 0 else m.uadd(l4, m.c_u32(off))
        byte_u = m.uand(m.f2u_bits(m.load_wg_i32("sq", idx_s)), ff)
        part = byte_u if sh == 0 else m.ushl(byte_u, m.c_u32(sh))
        pk_vw = part if off == 0 else m.uor(pk_vw, part)
    v_dst_u32 = m.uadd(m.load_pc(10), m.uadd(m.umul(pos, kv_words), m.uadd(m.umul(h, m.c_u32(words_c)), lid)))
    m.store_su32(v_dst_u32, pk_vw)
    lbl_write_vsc = m.nid()
    b += m._op(m.OpSelectionMerge, lbl_sc_v, 0)
    b += m._op(m.OpBranchConditional, cmp_z0, lbl_write_vsc, lbl_sc_v)
    b += m._op(m.OpLabel, lbl_write_vsc)
    v_sc_dst = m.uadd(m.load_pc(12), m.uadd(m.umul(pos, n_kv_heads), h))
    m.store_f32(v_sc_dst, v_sc)
    b += m._op(m.OpBranch, lbl_sc_v)
    b += m._op(m.OpLabel, lbl_sc_v)
    b += m._op(m.OpBranch, lbl_pk_v_done)

    b += m._op(m.OpLabel, lbl_pk_v_done)
    b += m._op(m.OpBranch, lbl_end)

    b += m._op(m.OpLabel, lbl_end)
    b += m._op(m.OpReturn)
    b += m._op(m.OpFunctionEnd)
    return m.build()


# -------------------------------------------------------------------------
# 5. Online-Softmax Split-KV FlashAttention (Full + CBA)
#    Dispatch: (n_heads, n_splits, batch_k), local_size_x = 32 (4 dims/thread)
#    PushConsts: u0=n_heads(16), u1=n_kv_heads(4), u2=n_splits, u3=pos0,
#                u4=q_off, u5=k_cache_layer_u32, u6=v_cache_layer_u32,
#                u7=k_sc_layer_f32, u8=v_sc_layer_f32, u9=partial_off,
#                u10=cba_k_con_layer, u11=cba_v_con_layer, u12=use_cba_attn,
#                u13=inv_sqrt_d_bits
# -------------------------------------------------------------------------
def build_flash_attn_split(head_dim_const: int = 128) -> bytes:
    n_threads = head_dim_const // 4
    part_stride = head_dim_const + 2
    m = SpvModule()
    m.init_common(n_threads, [("sf", "f32", n_threads)])

    # Function local variables: m_i, l_i, o0, o1, o2, o3
    p_fn_f32 = m.nid()
    m.types += m._op(m.OpTypePointer, p_fn_f32, m.SC_Function, m.f32_t)

    lbl_entry = m.nid(); lbl_cba_calc = m.nid(); lbl_cba_no = m.nid(); lbl_calc_done = m.nid()
    lbl_loop_hdr = m.nid(); lbl_loop_body = m.nid(); lbl_br_con = m.nid(); lbl_br_kv = m.nid()
    lbl_kv_ready = m.nid(); lbl_red_done = m.nid(); lbl_first = m.nid(); lbl_next_t = m.nid()
    lbl_sm_done = m.nid(); lbl_loop_cont = m.nid(); lbl_loop_exit = m.nid()
    lbl_w_meta = m.nid(); lbl_end = m.nid()

    b = m.body
    b += m._op(m.OpFunction, m.void_t, m.main_fn, 0, m.fn_t)
    b += m._op(m.OpLabel, lbl_entry)

    v_mi = m.nid(); v_li = m.nid()
    vo = [m.nid(), m.nid(), m.nid(), m.nid()]
    for v in [v_mi, v_li, *vo]:
        b += m._op(m.OpVariable, p_fn_f32, v, m.SC_Function)
    b += m._op(m.OpStore, v_mi, m.c_f32(-1e30))
    b += m._op(m.OpStore, v_li, m.c_f32(0.0))
    for v in vo:
        b += m._op(m.OpStore, v, m.c_f32(0.0))

    h = m.load_wg(0); sp = m.load_wg(1); bi = m.load_wg(2); lid = m.load_lid()
    n_heads = m.load_pc(0); n_kv_heads = m.load_pc(1); n_splits = m.load_pc(2)
    cur_pos = m.uadd(m.load_pc(3), bi)
    kv_mul = m.udiv(n_heads, n_kv_heads)
    kv_h = m.udiv(h, kv_mul)
    hd = m.c_u32(head_dim_const); dim = m.umul(n_heads, hd)
    kv_dim = m.umul(n_kv_heads, hd); kv_words = m.umul(n_kv_heads, m.c_u32(n_threads))
    l4 = m.umul(lid, m.c_u32(4))

    q_base = m.uadd(m.load_pc(4), m.uadd(m.umul(bi, dim), m.uadd(m.umul(h, hd), l4)))
    q = [m.load_f32(q_base if k == 0 else m.uadd(q_base, m.c_u32(k))) for k in range(4)]

    # Determine C (concept count) & total_T
    c16 = m.c_u32(16); c8 = m.c_u32(8); c0 = m.c_u32(0)
    use_cba = m.nid(); ge16 = m.nid(); cba_ok = m.nid()
    b += m._op(m.OpINotEqual, m.bool_t, use_cba, m.load_pc(12), c0)
    b += m._op(m.OpUGreaterThanEqual, m.bool_t, ge16, cur_pos, c16)
    b += m._op(m.OpLogicalAnd if False else 167, m.bool_t, cba_ok, use_cba, ge16) # OpLogicalAnd = 167
    b += m._op(m.OpSelectionMerge, lbl_calc_done, 0)
    b += m._op(m.OpBranchConditional, cba_ok, lbl_cba_calc, lbl_cba_no)

    b += m._op(m.OpLabel, lbl_cba_calc)
    C_val = m.udiv(cur_pos, c16)
    c_end = m.umul(C_val, c16)
    start_idx_cba = m.usub(c_end, c8)
    total_cba = m.uadd(C_val, m.uadd(m.usub(cur_pos, start_idx_cba), m.c_u32(1)))
    b += m._op(m.OpBranch, lbl_calc_done)

    b += m._op(m.OpLabel, lbl_cba_no)
    total_full = m.uadd(cur_pos, m.c_u32(1))
    b += m._op(m.OpBranch, lbl_calc_done)

    b += m._op(m.OpLabel, lbl_calc_done)
    C_eff = m.nid(); start_eff = m.nid(); total_T = m.nid()
    b += m._op(m.OpPhi, m.u32_t, C_eff, C_val, lbl_cba_calc, c0, lbl_cba_no)
    b += m._op(m.OpPhi, m.u32_t, start_eff, start_idx_cba, lbl_cba_calc, c0, lbl_cba_no)
    b += m._op(m.OpPhi, m.u32_t, total_T, total_cba, lbl_cba_calc, total_full, lbl_cba_no)

    k_cache_l = m.load_pc(5); v_cache_l = m.load_pc(6)
    k_sc_l = m.load_pc(7); v_sc_l = m.load_pc(8)
    cba_kc_l = m.load_pc(10); cba_vc_l = m.load_pc(11)
    inv_sqrt_d = m.u2f_bits(m.load_pc(13))

    # Loop idx = sp; idx < total_T; idx += n_splits
    idx_phi = m.nid(); idx_nxt = m.nid(); cmp_idx = m.nid()
    b += m._op(m.OpBranch, lbl_loop_hdr)
    b += m._op(m.OpLabel, lbl_loop_hdr)
    b += m._op(m.OpPhi, m.u32_t, idx_phi, sp, lbl_calc_done, idx_nxt, lbl_loop_cont)
    b += m._op(m.OpULessThan, m.bool_t, cmp_idx, idx_phi, total_T)
    b += m._op(m.OpLoopMerge, lbl_loop_exit, lbl_loop_cont, 0)
    b += m._op(m.OpBranchConditional, cmp_idx, lbl_loop_body, lbl_loop_exit)

    b += m._op(m.OpLabel, lbl_loop_body)
    is_con = m.nid()
    b += m._op(m.OpULessThan, m.bool_t, is_con, idx_phi, C_eff)
    b += m._op(m.OpSelectionMerge, lbl_kv_ready, 0)
    b += m._op(m.OpBranchConditional, is_con, lbl_br_con, lbl_br_kv)

    # Branch A: FP32 CBA Concept c = idx_phi
    b += m._op(m.OpLabel, lbl_br_con)
    kc_base = m.uadd(cba_kc_l, m.uadd(m.umul(idx_phi, kv_dim), m.uadd(m.umul(kv_h, hd), l4)))
    vc_base = m.uadd(cba_vc_l, m.uadd(m.umul(idx_phi, kv_dim), m.uadd(m.umul(kv_h, hd), l4)))
    k_con = [m.load_f32(kc_base if i == 0 else m.uadd(kc_base, m.c_u32(i))) for i in range(4)]
    v_con = [m.load_f32(vc_base if i == 0 else m.uadd(vc_base, m.c_u32(i))) for i in range(4)]
    ksc_con = m.c_f32(1.0); vsc_con = m.c_f32(1.0)
    b += m._op(m.OpBranch, lbl_kv_ready)

    # Branch B: Packed 4x INT8 TurboQuant KV t = start_eff + (idx_phi - C_eff)
    b += m._op(m.OpLabel, lbl_br_kv)
    t_pos = m.uadd(start_eff, m.usub(idx_phi, C_eff))
    w_off = m.uadd(m.umul(t_pos, kv_words), m.uadd(m.umul(kv_h, m.c_u32(n_threads)), lid))
    ku = m.u2i_bits(m.load_su32(m.uadd(k_cache_l, w_off)))
    vu = m.u2i_bits(m.load_su32(m.uadd(v_cache_l, w_off)))
    k_pk = [m.s2f(m.sext8(ku, m.c_i32(i * 8))) for i in range(4)]
    v_pk = [m.s2f(m.sext8(vu, m.c_i32(i * 8))) for i in range(4)]
    sc_idx = m.uadd(m.umul(t_pos, n_kv_heads), kv_h)
    ksc_pk = m.load_f32(m.uadd(k_sc_l, sc_idx))
    vsc_pk = m.load_f32(m.uadd(v_sc_l, sc_idx))
    b += m._op(m.OpBranch, lbl_kv_ready)

    # Merge K, V, scales
    b += m._op(m.OpLabel, lbl_kv_ready)
    kv = []; vv = []
    for i in range(4):
        pk = m.nid(); b += m._op(m.OpPhi, m.f32_t, pk, k_con[i], lbl_br_con, k_pk[i], lbl_br_kv); kv.append(pk)
    for i in range(4):
        pv = m.nid(); b += m._op(m.OpPhi, m.f32_t, pv, v_con[i], lbl_br_con, v_pk[i], lbl_br_kv); vv.append(pv)
    ksc = m.nid(); vsc = m.nid()
    b += m._op(m.OpPhi, m.f32_t, ksc, ksc_con, lbl_br_con, ksc_pk, lbl_br_kv)
    b += m._op(m.OpPhi, m.f32_t, vsc, vsc_con, lbl_br_con, vsc_pk, lbl_br_kv)

    # 4-elem local dot -> reduce32 -> score
    dot4 = m.fmul(q[0], kv[0])
    for i in range(1, 4):
        dot4 = m.fadd(dot4, m.fmul(q[i], kv[i]))
    m.store_wg_f32("sf", lid, dot4)
    m.barrier()
    m.emit_reduce_f32(lbl_kv_ready, "sf", lid, n_threads // 2, False, lbl_red_done)

    b += m._op(m.OpLabel, lbl_red_done)
    score = m.fmul(m.fmul(m.load_wg_f32("sf", c0), ksc), inv_sqrt_d)
    m.barrier() # ensure wg memory clean before next iteration

    # Online softmax update in registers
    old_m = m.nid(); old_l = m.nid()
    b += m._op(m.OpLoad, m.f32_t, old_m, v_mi)
    b += m._op(m.OpLoad, m.f32_t, old_l, v_li)
    is_empty = m.nid()
    b += m._op(m.OpFOrdLessThan, m.bool_t, is_empty, old_l, m.c_f32(0.5))
    b += m._op(m.OpSelectionMerge, lbl_sm_done, 0)
    b += m._op(m.OpBranchConditional, is_empty, lbl_first, lbl_next_t)

    b += m._op(m.OpLabel, lbl_first)
    b += m._op(m.OpStore, v_mi, score)
    b += m._op(m.OpStore, v_li, m.c_f32(1.0))
    for i in range(4):
        b += m._op(m.OpStore, vo[i], m.fmul(vsc, vv[i]))
    b += m._op(m.OpBranch, lbl_sm_done)

    b += m._op(m.OpLabel, lbl_next_t)
    nm = m.ext(GLSL_FMAX, old_m, score)
    ap = m.ext(GLSL_EXP, m.ext(GLSL_FMIN, m.fsub(old_m, nm), c0 if False else m.c_f32(0.0)))
    wt = m.ext(GLSL_EXP, m.ext(GLSL_FMIN, m.fsub(score, nm), m.c_f32(0.0)))
    nl = m.fadd(m.fmul(old_l, ap), wt)
    v_wt = m.fmul(wt, vsc)
    b += m._op(m.OpStore, v_mi, nm)
    b += m._op(m.OpStore, v_li, nl)
    for i in range(4):
        cur_o = m.nid(); b += m._op(m.OpLoad, m.f32_t, cur_o, vo[i])
        b += m._op(m.OpStore, vo[i], m.fadd(m.fmul(cur_o, ap), m.fmul(v_wt, vv[i])))
    b += m._op(m.OpBranch, lbl_sm_done)

    b += m._op(m.OpLabel, lbl_sm_done)
    b += m._op(m.OpBranch, lbl_loop_cont)
    b += m._op(m.OpLabel, lbl_loop_cont)
    b += m._op(m.OpIAdd, m.u32_t, idx_nxt, idx_phi, n_splits)
    b += m._op(m.OpBranch, lbl_loop_hdr)

    # Write partial out to state_f32[partial_off + (((bi*n_heads + h)*n_splits + sp) * 130)]
    b += m._op(m.OpLabel, lbl_loop_exit)
    slot = m.uadd(m.umul(m.uadd(m.umul(bi, n_heads), h), n_splits), sp)
    p_base = m.uadd(m.load_pc(9), m.umul(slot, m.c_u32(part_stride)))
    for i in range(4):
        ov = m.nid(); b += m._op(m.OpLoad, m.f32_t, ov, vo[i])
        m.store_f32(m.uadd(p_base, m.uadd(l4, m.c_u32(i))), ov)

    cmp_z = m.nid()
    b += m._op(m.OpULessThan, m.bool_t, cmp_z, lid, m.c_u32(1))
    b += m._op(m.OpSelectionMerge, lbl_end, 0)
    b += m._op(m.OpBranchConditional, cmp_z, lbl_w_meta, lbl_end)
    b += m._op(m.OpLabel, lbl_w_meta)
    fm = m.nid(); fl = m.nid()
    b += m._op(m.OpLoad, m.f32_t, fm, v_mi)
    b += m._op(m.OpLoad, m.f32_t, fl, v_li)
    m.store_f32(m.uadd(p_base, m.c_u32(head_dim_const)), fm)
    m.store_f32(m.uadd(p_base, m.c_u32(head_dim_const + 1)), fl)
    b += m._op(m.OpBranch, lbl_end)

    b += m._op(m.OpLabel, lbl_end)
    b += m._op(m.OpReturn)
    b += m._op(m.OpFunctionEnd)
    return m.build()


# -------------------------------------------------------------------------
# 6. Attn Split-KV Merge + AbsMax + INT32 Quantize
#    Dispatch: (batch_k, 1, 1), local_size_x = 64
#    PushConsts: u0=dim(2048), u1=n_heads(16), u2=n_splits, u3=partial_off,
#                u4=xb_off, u5=xq_off, u6=x_stride
# -------------------------------------------------------------------------
def build_attn_reduce_quant(head_dim_const: int = 128) -> bytes:
    part_stride = head_dim_const + 2
    shift_hd = 7 if head_dim_const == 128 else 6
    mask_hd = head_dim_const - 1
    m = SpvModule()
    m.init_common(64, [("sf", "f32", 64)])
    p_fn_f32 = m.nid(); m.types += m._op(m.OpTypePointer, p_fn_f32, m.SC_Function, m.f32_t)

    lbl_entry = m.nid(); lbl_p1_exit = m.nid(); lbl_r_done = m.nid()
    lbl_p2_exit = m.nid(); lbl_wr = m.nid(); lbl_end = m.nid()

    b = m.body
    b += m._op(m.OpFunction, m.void_t, m.main_fn, 0, m.fn_t)
    b += m._op(m.OpLabel, lbl_entry)
    vm = m.nid(); vl = m.nid(); vo = m.nid()
    for v in [vm, vl, vo]:
        b += m._op(m.OpVariable, p_fn_f32, v, m.SC_Function)

    bi = m.load_wg(0); lid = m.load_lid()
    dim = m.load_pc(0); n_heads = m.load_pc(1); n_splits = m.load_pc(2)
    part_off = m.load_pc(3)
    xb_b = m.uadd(m.load_pc(4), m.umul(bi, dim))
    xq_b = m.uadd(m.load_pc(5), m.umul(bi, m.load_pc(6)))

    p1_hdr = m.nid(); p1_body = m.nid(); p1_cont = m.nid()
    idx = m.nid(); ma_phi = m.nid(); ma_nxt = m.nid(); idx_nxt = m.nid(); cmp_idx = m.nid()
    b += m._op(m.OpBranch, p1_hdr)
    b += m._op(m.OpLabel, p1_hdr)
    b += m._op(m.OpPhi, m.u32_t, idx, lid, lbl_entry, idx_nxt, p1_cont)
    b += m._op(m.OpPhi, m.f32_t, ma_phi, m.c_f32(0.0), lbl_entry, ma_nxt, p1_cont)
    b += m._op(m.OpULessThan, m.bool_t, cmp_idx, idx, dim)
    b += m._op(m.OpLoopMerge, lbl_p1_exit, p1_cont, 0)
    b += m._op(m.OpBranchConditional, cmp_idx, p1_body, lbl_p1_exit)

    b += m._op(m.OpLabel, p1_body)
    h = m.ushr(idx, m.c_u32(shift_hd))
    d = m.uand(idx, m.c_u32(mask_hd))
    b += m._op(m.OpStore, vm, m.c_f32(-1e30))
    b += m._op(m.OpStore, vl, m.c_f32(0.0))
    b += m._op(m.OpStore, vo, m.c_f32(0.0))
    sp_exit = m.nid()

    def sp_body(spl, sp):
        slot = m.uadd(m.umul(m.uadd(m.umul(bi, n_heads), h), n_splits), sp)
        p_base = m.uadd(part_off, m.umul(slot, m.c_u32(part_stride)))
        ls = m.load_f32(m.uadd(p_base, m.c_u32(head_dim_const + 1)))
        ms = m.load_f32(m.uadd(p_base, m.c_u32(head_dim_const)))
        os_ = m.load_f32(m.uadd(p_base, d))

        cmp_pos = m.nid(); l_act = m.nid(); l_mrg = m.nid()
        l_f0 = m.nid(); l_fn = m.nid()
        b.extend(m._op(m.OpFOrdGreaterThan, m.bool_t, cmp_pos, ls, m.c_f32(0.5)))
        b.extend(m._op(m.OpSelectionMerge, l_mrg, 0))
        b.extend(m._op(m.OpBranchConditional, cmp_pos, l_act, l_mrg))
        b.extend(m._op(m.OpLabel, l_act))
        cm = m.nid(); cl = m.nid(); co = m.nid()
        b.extend(m._op(m.OpLoad, m.f32_t, cm, vm))
        b.extend(m._op(m.OpLoad, m.f32_t, cl, vl))
        b.extend(m._op(m.OpLoad, m.f32_t, co, vo))
        cmp_emp = m.nid()
        l_done_sp = m.nid()
        b.extend(m._op(m.OpFOrdLessThan, m.bool_t, cmp_emp, cl, m.c_f32(0.5)))
        b.extend(m._op(m.OpSelectionMerge, l_done_sp, 0))
        b.extend(m._op(m.OpBranchConditional, cmp_emp, l_f0, l_fn))
        b.extend(m._op(m.OpLabel, l_f0))
        b.extend(m._op(m.OpStore, vm, ms))
        b.extend(m._op(m.OpStore, vl, ls))
        b.extend(m._op(m.OpStore, vo, os_))
        b.extend(m._op(m.OpBranch, l_done_sp))
        b.extend(m._op(m.OpLabel, l_fn))
        nm = m.ext(GLSL_FMAX, cm, ms)
        sc_c = m.ext(GLSL_EXP, m.ext(GLSL_FMIN, m.fsub(cm, nm), m.c_f32(0.0)))
        sc_s = m.ext(GLSL_EXP, m.ext(GLSL_FMIN, m.fsub(ms, nm), m.c_f32(0.0)))
        b.extend(m._op(m.OpStore, vm, nm))
        b.extend(m._op(m.OpStore, vl, m.fadd(m.fmul(cl, sc_c), m.fmul(ls, sc_s))))
        b.extend(m._op(m.OpStore, vo, m.fadd(m.fmul(co, sc_c), m.fmul(os_, sc_s))))
        b.extend(m._op(m.OpBranch, l_done_sp))
        b.extend(m._op(m.OpLabel, l_done_sp))
        b.extend(m._op(m.OpBranch, l_mrg))
        b.extend(m._op(m.OpLabel, l_mrg))

    m.emit_for_u32(p1_body, m.c_u32(0), m.c_u32(1), n_splits, sp_body, sp_exit)
    b += m._op(m.OpLabel, sp_exit)
    fl = m.nid(); fo = m.nid()
    b += m._op(m.OpLoad, m.f32_t, fl, vl)
    b += m._op(m.OpLoad, m.f32_t, fo, vo)
    val = m.fdiv(fo, m.ext(GLSL_FMAX, fl, m.c_f32(1e-30)))
    m.store_f32(m.uadd(xb_b, idx), val)
    b += m._op(m.OpExtInst, m.f32_t, ma_nxt, m.glsl_ext, GLSL_FMAX, ma_phi, m.ext(GLSL_FABS, val))
    b += m._op(m.OpBranch, p1_cont)
    b += m._op(m.OpLabel, p1_cont)
    b += m._op(m.OpIAdd, m.u32_t, idx_nxt, idx, m.c_u32(64))
    b += m._op(m.OpBranch, p1_hdr)

    b += m._op(m.OpLabel, lbl_p1_exit)
    m.store_wg_f32("sf", lid, ma_phi)
    m.barrier()
    m.emit_reduce64_f32(lbl_p1_exit, "sf", lid, True, lbl_r_done)

    b += m._op(m.OpLabel, lbl_r_done)
    max_abs = m.ext(GLSL_FMAX, m.load_wg_f32("sf", m.c_u32(0)), m.c_f32(1e-8))
    x_scale = m.fdiv(m.c_f32(1024.0), max_abs)
    inv_sc = m.fdiv(max_abs, m.c_f32(1024.0))

    def p2_body(_, i2):
        q = m.f2s(m.ext(GLSL_ROUND_EVEN, m.fmul(m.load_f32(m.uadd(xb_b, i2)), x_scale)))
        m.store_si32(m.uadd(xq_b, i2), q)

    m.emit_for_u32(lbl_r_done, lid, m.c_u32(64), dim, p2_body, lbl_p2_exit)

    b += m._op(m.OpLabel, lbl_p2_exit)
    cmp_z = m.nid()
    b += m._op(m.OpULessThan, m.bool_t, cmp_z, lid, m.c_u32(1))
    b += m._op(m.OpSelectionMerge, lbl_end, 0)
    b += m._op(m.OpBranchConditional, cmp_z, lbl_wr, lbl_end)
    b += m._op(m.OpLabel, lbl_wr)
    m.store_su32(m.uadd(xq_b, dim), m.f2u_bits(inv_sc))
    b += m._op(m.OpBranch, lbl_end)

    b += m._op(m.OpLabel, lbl_end)
    b += m._op(m.OpReturn)
    b += m._op(m.OpFunctionEnd)
    return m.build()


# -------------------------------------------------------------------------
# 7. Parallel Register-Resident Batch CBA Accum + Chunk Commit + Snap
#    Replaces serialized per-token host barriers with 1 dispatch per layer.
#    Dispatch: (n_kv_heads, 1, 1), local_size_x = head_dim_const // 2
#    PushConsts: u0=n_kv_heads, u1=pos0, u2=batch_k, u3=k_off, u4=v_off,
#                u5=cba_roles_off, u6=cba_k_acc_l, u7=cba_v_acc_l,
#                u8=cba_k_con_l, u9=cba_v_con_l, u10=cba_snap_k_base,
#                u11=cba_snap_v_base, u12=l_cba, u13=num_cba_layers, u14=save_snap
# -------------------------------------------------------------------------
def build_cba_accum_batch(head_dim_const: int = 128) -> bytes:
    n_threads = head_dim_const // 2
    m = SpvModule()
    m.init_common(n_threads)
    p_fn_f32 = m.nid()
    m.types += m._op(m.OpTypePointer, p_fn_f32, m.SC_Function, m.f32_t)

    lbl_entry = m.nid(); lbl_init_z = m.nid(); lbl_init_ld = m.nid()
    lbl_init_done = m.nid(); lbl_loop_done = m.nid()

    b = m.body
    b += m._op(m.OpFunction, m.void_t, m.main_fn, 0, m.fn_t)
    b += m._op(m.OpLabel, lbl_entry)

    v_ak0 = m.nid(); v_ak1 = m.nid(); v_av0 = m.nid(); v_av1 = m.nid()
    for v in (v_ak0, v_ak1, v_av0, v_av1):
        b += m._op(m.OpVariable, p_fn_f32, v, m.SC_Function)

    kv_h = m.load_wg(0); lid = m.load_lid()
    n_kv = m.load_pc(0); pos0 = m.load_pc(1); batch_k = m.load_pc(2)
    hd = m.c_u32(head_dim_const); half_hd = m.c_u32(n_threads); kv_dim = m.umul(n_kv, hd)
    idx0 = lid; idx1 = m.uadd(lid, half_hd)

    ka_base = m.uadd(m.load_pc(6), m.umul(kv_h, hd))
    va_base = m.uadd(m.load_pc(7), m.umul(kv_h, hd))

    # Load existing partial chunk accumulator once at pos0 unless starting a fresh chunk
    j0 = m.umod(pos0, m.c_u32(16))
    cmp_j0 = m.nid()
    b += m._op(m.OpIEqual, m.bool_t, cmp_j0, j0, m.c_u32(0))
    b += m._op(m.OpSelectionMerge, lbl_init_done, 0)
    b += m._op(m.OpBranchConditional, cmp_j0, lbl_init_z, lbl_init_ld)

    b += m._op(m.OpLabel, lbl_init_z)
    fzero = m.c_f32(0.0)
    for v in (v_ak0, v_ak1, v_av0, v_av1):
        b += m._op(m.OpStore, v, fzero)
    b += m._op(m.OpBranch, lbl_init_done)

    b += m._op(m.OpLabel, lbl_init_ld)
    b += m._op(m.OpStore, v_ak0, m.load_f32(m.uadd(ka_base, idx0)))
    b += m._op(m.OpStore, v_ak1, m.load_f32(m.uadd(ka_base, idx1)))
    b += m._op(m.OpStore, v_av0, m.load_f32(m.uadd(va_base, idx0)))
    b += m._op(m.OpStore, v_av1, m.load_f32(m.uadd(va_base, idx1)))
    b += m._op(m.OpBranch, lbl_init_done)

    b += m._op(m.OpLabel, lbl_init_done)

    k_off = m.load_pc(3); v_off = m.load_pc(4); roles_off = m.load_pc(5)
    kc_off = m.load_pc(8); vc_off = m.load_pc(9)
    sk_off = m.load_pc(10); sv_off = m.load_pc(11)
    l_cba = m.load_pc(12); num_cba = m.load_pc(13); save_snap = m.load_pc(14)

    def batch_body(_, bi):
        lbl_sn = m.nid(); lbl_sn_done = m.nid()
        lbl_cm = m.nid(); lbl_cm_done = m.nid()

        pos_t = m.uadd(pos0, bi)
        chunk = m.udiv(pos_t, m.c_u32(16))
        j = m.umod(pos_t, m.c_u32(16))

        r_base = m.uadd(roles_off, m.umul(j, hd))
        r0 = m.load_f32(m.uadd(r_base, idx0)); r1 = m.load_f32(m.uadd(r_base, idx1))

        kh_off = m.uadd(k_off, m.uadd(m.umul(bi, kv_dim), m.umul(kv_h, hd)))
        vh_off = m.uadd(v_off, m.uadd(m.umul(bi, kv_dim), m.umul(kv_h, hd)))
        k0 = m.load_f32(m.uadd(kh_off, idx0)); k1 = m.load_f32(m.uadd(kh_off, idx1))
        v0 = m.load_f32(m.uadd(vh_off, idx0)); v1 = m.load_f32(m.uadd(vh_off, idx1))

        p_ak0 = m.nid(); p_ak1 = m.nid(); p_av0 = m.nid(); p_av1 = m.nid()
        b.extend(m._op(m.OpLoad, m.f32_t, p_ak0, v_ak0))
        b.extend(m._op(m.OpLoad, m.f32_t, p_ak1, v_ak1))
        b.extend(m._op(m.OpLoad, m.f32_t, p_av0, v_av0))
        b.extend(m._op(m.OpLoad, m.f32_t, p_av1, v_av1))

        n_ak0 = m.fadd(p_ak0, m.fmul(k0, r0)); n_ak1 = m.fadd(p_ak1, m.fmul(k1, r1))
        n_av0 = m.fadd(p_av0, m.fmul(v0, r0)); n_av1 = m.fadd(p_av1, m.fmul(v1, r1))
        b.extend(m._op(m.OpStore, v_ak0, n_ak0))
        b.extend(m._op(m.OpStore, v_ak1, n_ak1))
        b.extend(m._op(m.OpStore, v_av0, n_av0))
        b.extend(m._op(m.OpStore, v_av1, n_av1))

        cmp_sn = m.nid()
        b.extend(m._op(m.OpINotEqual, m.bool_t, cmp_sn, save_snap, m.c_u32(0)))
        b.extend(m._op(m.OpSelectionMerge, lbl_sn_done, 0))
        b.extend(m._op(m.OpBranchConditional, cmp_sn, lbl_sn, lbl_sn_done))
        b.extend(m._op(m.OpLabel, lbl_sn))
        slot_off = m.uadd(m.umul(m.uadd(m.umul(bi, num_cba), l_cba), kv_dim), m.umul(kv_h, hd))
        skb = m.uadd(sk_off, slot_off); svb = m.uadd(sv_off, slot_off)
        m.store_f32(m.uadd(skb, idx0), n_ak0); m.store_f32(m.uadd(skb, idx1), n_ak1)
        m.store_f32(m.uadd(svb, idx0), n_av0); m.store_f32(m.uadd(svb, idx1), n_av1)
        b.extend(m._op(m.OpBranch, lbl_sn_done))
        b.extend(m._op(m.OpLabel, lbl_sn_done))

        cmp_j15 = m.nid()
        b.extend(m._op(m.OpIEqual, m.bool_t, cmp_j15, j, m.c_u32(15)))
        b.extend(m._op(m.OpSelectionMerge, lbl_cm_done, 0))
        b.extend(m._op(m.OpBranchConditional, cmp_j15, lbl_cm, lbl_cm_done))
        b.extend(m._op(m.OpLabel, lbl_cm))
        inv_sq = m.c_f32(0.25)
        kc_dst = m.uadd(kc_off, m.uadd(m.umul(chunk, kv_dim), m.umul(kv_h, hd)))
        vc_dst = m.uadd(vc_off, m.uadd(m.umul(chunk, kv_dim), m.umul(kv_h, hd)))
        m.store_f32(m.uadd(kc_dst, idx0), m.fmul(n_ak0, inv_sq))
        m.store_f32(m.uadd(kc_dst, idx1), m.fmul(n_ak1, inv_sq))
        m.store_f32(m.uadd(vc_dst, idx0), m.fmul(n_av0, inv_sq))
        m.store_f32(m.uadd(vc_dst, idx1), m.fmul(n_av1, inv_sq))
        for v in (v_ak0, v_ak1, v_av0, v_av1):
            b.extend(m._op(m.OpStore, v, fzero))
        b.extend(m._op(m.OpBranch, lbl_cm_done))
        b.extend(m._op(m.OpLabel, lbl_cm_done))

    m.emit_for_u32(lbl_init_done, m.c_u32(0), m.c_u32(1), batch_k, batch_body, lbl_loop_done)

    b += m._op(m.OpLabel, lbl_loop_done)
    f_ak0 = m.nid(); f_ak1 = m.nid(); f_av0 = m.nid(); f_av1 = m.nid()
    b += m._op(m.OpLoad, m.f32_t, f_ak0, v_ak0); b += m._op(m.OpLoad, m.f32_t, f_ak1, v_ak1)
    b += m._op(m.OpLoad, m.f32_t, f_av0, v_av0); b += m._op(m.OpLoad, m.f32_t, f_av1, v_av1)
    m.store_f32(m.uadd(ka_base, idx0), f_ak0); m.store_f32(m.uadd(ka_base, idx1), f_ak1)
    m.store_f32(m.uadd(va_base, idx0), f_av0); m.store_f32(m.uadd(va_base, idx1), f_av1)

    b += m._op(m.OpReturn)
    b += m._op(m.OpFunctionEnd)
    return m.build()


def emit_c_array(name: str, data: bytes) -> str:
    lines = []
    for i in range(0, len(data), 12):
        chunk = data[i : i + 12]
        lines.append("  " + ", ".join(f"0x{x:02x}" for x in chunk))
    return (
        f"static const unsigned char {name}[] = {{\n"
        + ",\n".join(lines)
        + f"\n}};\nstatic const unsigned int {name}_len = {len(data)};\n\n"
    )


def main():
    out_dir = Path(__file__).resolve().parent
    shaders = [
        ("wnn_full_matmul_spv", build_matmul_batch(8)),
        ("wnn_full_matmul_prefill_spv", build_matmul_prefill64()),
        ("wnn_full_rmsnorm_quant_spv", build_rmsnorm_quant()),
        ("wnn_full_swiglu_quant_spv", build_swiglu_quant()),
        ("wnn_full_rope_kv_store_spv", build_rope_kv_store(128)),
        ("wnn_full_flash_attn_split_spv", build_flash_attn_split(128)),
        ("wnn_full_attn_reduce_quant_spv", build_attn_reduce_quant(128)),
        ("wnn_full_cba_accum_batch_spv", build_cba_accum_batch(128)),
        ("wnn_hd64_rope_kv_store_spv", build_rope_kv_store(64)),
        ("wnn_hd64_flash_attn_split_spv", build_flash_attn_split(64)),
        ("wnn_hd64_attn_reduce_quant_spv", build_attn_reduce_quant(64)),
        ("wnn_hd64_cba_accum_batch_spv", build_cba_accum_batch(64)),
    ]
    parts = [
        "#ifndef WNN_SMOLLM3_FULL_GPU_SPV_H\n",
        "#define WNN_SMOLLM3_FULL_GPU_SPV_H\n\n",
    ]
    for name, spv in shaders:
        parts.append(emit_c_array(name, spv))
        print(f"  Emitted {name}: {len(spv)} bytes")
    parts.append("#endif /* WNN_SMOLLM3_FULL_GPU_SPV_H */\n")
    hdr_path = out_dir / "wnn_smollm3_full_gpu_spv.h"
    hdr_path.write_text("".join(parts), encoding="utf-8")
    print(f"Generated {hdr_path.name}")


if __name__ == "__main__":
    main()
