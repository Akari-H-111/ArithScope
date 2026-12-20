import TailBudget
import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Analysis.SpecialFunctions.Exp

namespace CertifiedTail
open Finset
variable {E : Type} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

theorem cone (x a q : E) (t τ R L : ℝ) (ht : 0 ≤ t)
    (hx : ‖x‖ ≤ R) (hb : inner ℝ a x + τ * ‖x‖ ≤ L) :
    inner ℝ q x ≤ t * L + max 0 (‖q - t • a‖ - t * τ) * R := by
  have h := real_inner_le_norm (q - t • a) x
  rw [inner_sub_left, real_inner_smul_left] at h
  have he := mul_le_mul_of_nonneg_left hb ht
  have hh : (‖q - t • a‖ - t * τ) * ‖x‖ ≤ max 0 (‖q - t • a‖ - t * τ) * R :=
    (mul_le_mul_of_nonneg_right (le_max_right _ _) (norm_nonneg x)).trans
      (mul_le_mul_of_nonneg_left hx (le_max_left _ _))
  linarith only [h,he,hh]

theorem alibi_mass (x : ℕ → E) (q : E) (s R H : ℝ) (hs : 0 < s)
    (w k : ℕ) (hx : ∀ i ∈ range k, ‖x i‖ ≤ R) :
    ∑ i ∈ range k, Real.exp (inner ℝ q (x i) - s * ↑(w + i) - H) ≤
      Real.exp (‖q‖ * R - H) * Real.exp (-s) ^ w / (1 - Real.exp (-s)) := by
  apply tail_mass_le _ _ _ _ _ (Real.exp_pos _).le (Real.exp_pos _).le
    (Real.exp_lt_one_iff.mpr (by linarith))
  intro i hi
  rw [← Real.exp_nat_mul, ← Real.exp_add]
  apply Real.exp_monotone
  have h := (real_inner_le_norm q (x i)).trans
    (mul_le_mul_of_nonneg_left (hx i hi) (norm_nonneg q))
  linarith only [h]

theorem geometric_factor (s : ℝ) (hs : 0 < s) :
    1 / (1 - Real.exp (-s)) ≤ 1 + 1 / s := by
  have he : 0 < 1 - Real.exp (-s) := sub_pos.mpr (Real.exp_lt_one_iff.mpr (by linarith))
  rw [div_le_iff₀ he,Real.exp_neg]
  have e := Real.add_one_le_exp s
  have pos := Real.exp_pos s
  field_simp
  linarith only [e]

#print axioms cone
#print axioms alibi_mass
#print axioms geometric_factor
end CertifiedTail
