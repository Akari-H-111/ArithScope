import Mathlib.Analysis.SpecialFunctions.Exponential
import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

namespace SharedPrefix
open Finset

noncomputable def rem (x : ℝ) := Real.exp x - 1 - x

theorem tail_series (x : ℝ) :
    HasSum (fun i : ℕ => x^(i+2) / (Nat.factorial (i+2) : ℝ)) (rem x) := by
  have h := (hasSum_nat_add_iff' 2).mpr (NormedSpace.expSeries_div_hasSum_exp x)
  simpa [rem, Real.exp_eq_exp_ℝ, sum_range_succ, sub_add_eq_sub_sub] using h

theorem remainder (x b : ℝ) (hb : 0 < b) (hx : |x| ≤ b) :
    0 ≤ rem x ∧ rem x ≤ rem b / b^2 * x^2 := by
  constructor
  · unfold rem
    linarith [Real.add_one_le_exp x]
  have h : rem x * b^2 ≤ rem b * x^2 := by
    refine hasSum_le ?_ ((tail_series x).mul_right (b^2)) ((tail_series b).mul_right (x^2))
    intro i
    have he : x^i ≤ b^i := (le_abs_self _).trans (by
      rw [abs_pow]; exact pow_le_pow_left₀ (abs_nonneg x) hx i)
    have hh := mul_le_mul_of_nonneg_right he (mul_nonneg (sq_nonneg x) (sq_nonneg b))
    rw [pow_add,pow_add,div_mul_eq_mul_div,div_mul_eq_mul_div]
    apply div_le_div_of_nonneg_right _ (Nat.cast_nonneg _)
    linarith only [hh]
  rw [div_mul_eq_mul_div]
  exact (le_div_iff₀ (pow_pos hb _)).mpr h

theorem weighted {I : Type} [Fintype I] (p d : I → ℝ) (b v : ℝ) (hb : 0 < b)
    (hp : ∀ i, 0 ≤ p i) (hd : ∀ i, |d i| ≤ b)
    (hv : ∑ i, p i * d i ^ 2 ≤ v) :
    0 ≤ ∑ i, p i * rem (d i) ∧ ∑ i, p i * rem (d i) ≤ rem b / b^2 * v := by
  have hn : 0 ≤ rem b := by unfold rem; linarith [Real.add_one_le_exp b]
  constructor
  · exact sum_nonneg (fun i _ => mul_nonneg (hp i) (remainder _ b hb (hd i)).1)
  refine le_trans ?_ (mul_le_mul_of_nonneg_left hv (div_nonneg hn (sq_nonneg b)))
  rw [mul_sum]
  refine sum_le_sum (fun i _ => ?_)
  rw [mul_left_comm (rem b / b^2)]
  exact mul_le_mul_of_nonneg_left (remainder _ b hb (hd i)).2 (hp i)

#print axioms remainder
#print axioms weighted
end SharedPrefix
