import Mathlib.Analysis.Complex.Exponential
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

namespace Omit

def low : ℕ → ℕ
  | 0 => 2^56
  | n+1 => low n * 4095 / 4096

def high : ℕ → ℕ
  | 0 => 2^56
  | n+1 => (high n * 4096 + 4096) / 4097

theorem geometric (n : ℕ) :
    (low n : ℝ) ≤ 2^56 * Real.exp (-(n : ℝ)/4096) ∧
    2^56 * Real.exp (-(n : ℝ)/4096) ≤ high n := by
  induction n with
  | zero => norm_num [low, high]
  | succ n ih =>
    have h : Real.exp (-(1:ℝ)/4096) ≤ 4096/4097 := by
      rw [neg_div, Real.exp_neg, ← one_div, div_le_iff₀ (Real.exp_pos _)]
      linarith only [Real.add_one_le_exp ((1:ℝ)/4096)]
    have g : (4095:ℝ)/4096 ≤ Real.exp (-(1:ℝ)/4096) := by
      linarith only [Real.add_one_le_exp (-(1:ℝ)/4096)]
    rw [Nat.cast_succ, show -((n:ℝ)+1)/4096 = -(n:ℝ)/4096 + -1/4096 by ring,
      Real.exp_add, ← mul_assoc]
    constructor
    · have a : (low (n+1) : ℝ)*4096 ≤ low n * (4095:ℝ) := by
        exact_mod_cast Nat.div_mul_le_self (low n * 4095) 4096
      refine le_trans ?_ (mul_le_mul ih.1 g (by norm_num) (by positivity))
      linarith
    · have b : high n * 4096 ≤ high (n+1) * 4097 := by
        have t := Nat.lt_mul_div_succ (high n * 4096 + 4096) (by decide : 0 < 4097)
        rw [high]
        omega
      have a : (high n : ℝ)*4096 ≤ high (n+1) * (4097:ℝ) := by exact_mod_cast b
      refine le_trans (mul_le_mul ih.2 h (Real.exp_pos _).le (Nat.cast_nonneg _)) ?_
      linarith

def loBound (n : ℕ) := if n < 139264 then low n / 4096 else 0
def hiBound (n : ℕ) := (high (min n 139264) + 4095) / 4096

theorem table_bounds (n : ℕ) :
    (loBound n : ℝ) ≤ 2^44 * Real.exp (-(n : ℝ)/4096) ∧
    2^44 * Real.exp (-(n : ℝ)/4096) ≤ hiBound n := by
  constructor
  · unfold loBound
    split
    · have h : ((low n / 4096 : ℕ) : ℝ) * 4096 ≤ low n := by
        exact_mod_cast Nat.div_mul_le_self (low n) 4096
      linarith only [h, (geometric n).1]
    · rw [Nat.cast_zero]; positivity
  · let k := min n 139264
    have hk : (k:ℝ) ≤ n := by exact_mod_cast min_le_left n 139264
    have h : high k ≤ hiBound n * 4096 := by
      change high k ≤ (high k + 4095) / 4096 * 4096
      have t := Nat.lt_mul_div_succ (high k + 4095) (by decide : 0 < 4096)
      omega
    have t : (high k:ℝ) ≤ hiBound n * (4096:ℝ) := by exact_mod_cast h
    have he := Real.exp_le_exp.mpr (show -(n:ℝ)/4096 ≤ -(k:ℝ)/4096 by linarith)
    linarith only [t, he, (geometric k).2]

#print axioms table_bounds
end Omit
