import Mathlib.Analysis.Normed.Module.Basic
import Mathlib.Analysis.Normed.Group.Real
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Abel

/-!
# Shared-prefix reuse: aggregate error bound

The weighted softmax prefix is approximated by a first-order Taylor term plus an
exact suffix. The true normalizer is `Z + T` and the true numerator is `Y`, with
`‖Y‖ ≤ Z + T`. The approximate numerator is `N = Y - O`; its coefficients may be
signed, so we never assume `‖N‖ ≤ Z`. The scalar remainder `T` satisfies
`0 ≤ T ≤ B` and the vector remainder satisfies `‖O‖ ≤ T`. The approximation uses
the worst-case normalizer `Z + B`.
-/

namespace SharedPrefix

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- Main bound: `‖Y/(Z+T) − N/(Z+B)‖ ≤ B/(Z+B)` with `N = Y - O`. -/
theorem reuse_error (Y O : E) (Z T B : ℝ) (hZ : 0 < Z) (hT : 0 ≤ T) (hTB : T ≤ B)
    (hO : ‖O‖ ≤ T) (hY : ‖Y‖ ≤ Z + T) :
    ‖(Z + T)⁻¹ • Y - (Z + B)⁻¹ • (Y - O)‖ ≤ B / (Z + B) := by
  have hZT : 0 < Z + T := by linarith
  have hZB : 0 < Z + B := by linarith
  have hd : 0 ≤ (Z + T)⁻¹ - (Z + B)⁻¹ :=
    sub_nonneg.mpr (inv_anti₀ hZT (by linarith))
  have hc : 0 ≤ (Z + B)⁻¹ := inv_nonneg.mpr hZB.le
  have e : (Z + T)⁻¹ • Y - (Z + B)⁻¹ • (Y - O)
      = ((Z + T)⁻¹ - (Z + B)⁻¹) • Y + (Z + B)⁻¹ • O := by
    simp only [smul_sub, sub_smul]; abel
  rw [e]
  calc ‖((Z + T)⁻¹ - (Z + B)⁻¹) • Y + (Z + B)⁻¹ • O‖
      ≤ ‖((Z + T)⁻¹ - (Z + B)⁻¹) • Y‖ + ‖(Z + B)⁻¹ • O‖ := norm_add_le _ _
    _ = ((Z + T)⁻¹ - (Z + B)⁻¹) * ‖Y‖ + (Z + B)⁻¹ * ‖O‖ := by
        rw [norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs,
          abs_of_nonneg hd, abs_of_nonneg hc]
    _ ≤ ((Z + T)⁻¹ - (Z + B)⁻¹) * (Z + T) + (Z + B)⁻¹ * T :=
        add_le_add (mul_le_mul_of_nonneg_left hY hd) (mul_le_mul_of_nonneg_left hO hc)
    _ = B / (Z + B) := by
        rw [sub_mul, inv_mul_cancel₀ hZT.ne']
        field_simp
        ring

/-- Tolerance: `B/(Z+B) ≤ ε` whenever `(1 − ε) B ≤ ε Z`. -/
theorem ratio_le_eps (Z B ε : ℝ) (hZB : 0 < Z + B) (h : (1 - ε) * B ≤ ε * Z) :
    B / (Z + B) ≤ ε := by
  rw [div_le_iff₀ hZB]
  linarith

/-- Extra numerator error: if the numerator actually used, `N'`, is within `P` of
`N = Y - O`, the bound becomes `(B + P)/(Z + B)`. -/
theorem reuse_error_extra (Y O N' : E) (Z T B P : ℝ) (hZ : 0 < Z) (hT : 0 ≤ T)
    (hTB : T ≤ B) (hO : ‖O‖ ≤ T) (hY : ‖Y‖ ≤ Z + T) (hP : ‖(Y - O) - N'‖ ≤ P) :
    ‖(Z + T)⁻¹ • Y - (Z + B)⁻¹ • N'‖ ≤ (B + P) / (Z + B) := by
  have hZB : 0 < Z + B := by linarith
  have hc : 0 ≤ (Z + B)⁻¹ := inv_nonneg.mpr hZB.le
  have e : (Z + T)⁻¹ • Y - (Z + B)⁻¹ • N'
      = ((Z + T)⁻¹ • Y - (Z + B)⁻¹ • (Y - O)) + (Z + B)⁻¹ • ((Y - O) - N') := by
    simp only [smul_sub]; abel
  rw [e]
  calc ‖((Z + T)⁻¹ • Y - (Z + B)⁻¹ • (Y - O)) + (Z + B)⁻¹ • ((Y - O) - N')‖
      ≤ ‖(Z + T)⁻¹ • Y - (Z + B)⁻¹ • (Y - O)‖ + ‖(Z + B)⁻¹ • ((Y - O) - N')‖ :=
        norm_add_le _ _
    _ ≤ B / (Z + B) + (Z + B)⁻¹ * P := by
        refine add_le_add (reuse_error Y O Z T B hZ hT hTB hO hY) ?_
        rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg hc]
        exact mul_le_mul_of_nonneg_left hP hc
    _ = (B + P) / (Z + B) := by
        rw [add_div, div_eq_inv_mul P]

end SharedPrefix

#print axioms SharedPrefix.reuse_error
#print axioms SharedPrefix.ratio_le_eps
#print axioms SharedPrefix.reuse_error_extra
