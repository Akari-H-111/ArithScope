/-
  Certified tail budget for omitted attention mass (finite, real facts).

  1. `tail_mass_le`: if the omitted mass is `T = ∑_{i<k} u i` with
     `u i ≤ C * r^(w+i)`, `0 ≤ r < 1` and `0 ≤ C`, then `T ≤ C * r^w / (1 - r)`.
  2. `truncation_error_le`: in any real normed space, let `N` be the retained
     numerator with `‖N‖ ≤ Z` (mass `Z > 0`, vectors of norm ≤ 1) and `O` the
     omitted numerator with `‖O‖ ≤ T`, `0 ≤ T ≤ B`. Returning `N / (Z + B)`
     instead of the true mean `(N + O) / (Z + T)` has error at most `B / (Z + B)`.
  3. `certified_tail_error_le`: the two facts combined, with `B = C r^w / (1 - r)`.
-/
import Mathlib.Analysis.Normed.Module.Basic
import Mathlib.Analysis.Normed.Group.Real
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Abel

open Finset

namespace CertifiedTail

/-- Finite geometric sum identity, proved by induction. -/
theorem geom_sum_mul_one_sub (r : ℝ) (k : ℕ) :
    (∑ i ∈ range k, r ^ i) * (1 - r) = 1 - r ^ k := by
  induction k with
  | zero => simp
  | succ n ih =>
    rw [sum_range_succ, add_mul, ih, pow_succ]
    ring

theorem geom_sum_le_inv (r : ℝ) (h0 : 0 ≤ r) (h1 : r < 1) (k : ℕ) :
    ∑ i ∈ range k, r ^ i ≤ 1 / (1 - r) := by
  have hpos : 0 < 1 - r := by linarith
  rw [le_div_iff₀ hpos, geom_sum_mul_one_sub]
  have : 0 ≤ r ^ k := pow_nonneg h0 k
  linarith

/-- Omitted mass beyond window `w` is bounded by the geometric tail. -/
theorem tail_mass_le (C r : ℝ) (w k : ℕ) (u : ℕ → ℝ)
    (hC : 0 ≤ C) (h0 : 0 ≤ r) (h1 : r < 1)
    (hu : ∀ i ∈ range k, u i ≤ C * r ^ (w + i)) :
    ∑ i ∈ range k, u i ≤ C * r ^ w / (1 - r) := by
  have hcw : 0 ≤ C * r ^ w := mul_nonneg hC (pow_nonneg h0 w)
  calc ∑ i ∈ range k, u i ≤ ∑ i ∈ range k, C * r ^ (w + i) := sum_le_sum hu
    _ = C * r ^ w * ∑ i ∈ range k, r ^ i := by
        rw [mul_sum]; refine sum_congr rfl (fun i _ => ?_); rw [pow_add]; ring
    _ ≤ C * r ^ w * (1 / (1 - r)) :=
        mul_le_mul_of_nonneg_left (geom_sum_le_inv r h0 h1 k) hcw
    _ = C * r ^ w / (1 - r) := by ring

/-- Error of returning the retained numerator divided by `Z + B`. -/
theorem truncation_error_le {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (N O : E) (Z T B : ℝ) (hZ : 0 < Z) (hT : 0 ≤ T) (hTB : T ≤ B)
    (hN : ‖N‖ ≤ Z) (hO : ‖O‖ ≤ T) :
    ‖(Z + T)⁻¹ • (N + O) - (Z + B)⁻¹ • N‖ ≤ B / (Z + B) := by
  have hZT : 0 < Z + T := by linarith
  have hZB : 0 < Z + B := by linarith
  have key : (Z + T)⁻¹ • (N + O) - (Z + B)⁻¹ • N
      = ((Z + T)⁻¹ - (Z + B)⁻¹) • N + (Z + T)⁻¹ • O := by
    rw [smul_add, sub_smul]; abel
  have hab : 0 ≤ (Z + T)⁻¹ - (Z + B)⁻¹ :=
    sub_nonneg.mpr (inv_anti₀ hZT (by linarith))
  have ha : 0 ≤ (Z + T)⁻¹ := inv_nonneg.mpr hZT.le
  rw [key]
  calc ‖((Z + T)⁻¹ - (Z + B)⁻¹) • N + (Z + T)⁻¹ • O‖
      ≤ ‖((Z + T)⁻¹ - (Z + B)⁻¹) • N‖ + ‖(Z + T)⁻¹ • O‖ := norm_add_le _ _
    _ = ((Z + T)⁻¹ - (Z + B)⁻¹) * ‖N‖ + (Z + T)⁻¹ * ‖O‖ := by
        rw [norm_smul, norm_smul, Real.norm_of_nonneg hab, Real.norm_of_nonneg ha]
    _ ≤ ((Z + T)⁻¹ - (Z + B)⁻¹) * Z + (Z + T)⁻¹ * T :=
        add_le_add (mul_le_mul_of_nonneg_left hN hab) (mul_le_mul_of_nonneg_left hO ha)
    _ = B / (Z + B) := by
        field_simp
        ring

/-- Combined certificate: geometric upper weights give the budget `B`, and
returning `N / (Z + B)` is within `B / (Z + B)` of the true weighted mean. -/
theorem certified_tail_error_le {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (N O : E) (Z C r : ℝ) (w k : ℕ) (u : ℕ → ℝ)
    (hZ : 0 < Z) (hC : 0 ≤ C) (h0 : 0 ≤ r) (h1 : r < 1)
    (hu0 : ∀ i ∈ range k, 0 ≤ u i)
    (hu : ∀ i ∈ range k, u i ≤ C * r ^ (w + i))
    (hN : ‖N‖ ≤ Z) (hO : ‖O‖ ≤ ∑ i ∈ range k, u i) :
    ‖(Z + ∑ i ∈ range k, u i)⁻¹ • (N + O) - (Z + C * r ^ w / (1 - r))⁻¹ • N‖
      ≤ (C * r ^ w / (1 - r)) / (Z + C * r ^ w / (1 - r)) :=
  truncation_error_le N O Z _ _ hZ (sum_nonneg hu0)
    (tail_mass_le C r w k u hC h0 h1 hu) hN hO

end CertifiedTail

#print axioms CertifiedTail.tail_mass_le
#print axioms CertifiedTail.truncation_error_le
#print axioms CertifiedTail.certified_tail_error_le
