import Mathlib.Analysis.Normed.Module.Basic
import Mathlib.Analysis.Normed.Group.Real
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

namespace FreeDecode.Ratio

variable {E : Type} [NormedAddCommGroup E] [NormedSpace ℝ E]

theorem local_error (v w : E) (Z z a b : ℝ)
    (hZ : 0 < Z) (hz : 0 < z)
    (hw : ‖w‖ ≤ z) (hn : ‖v - w‖ ≤ a) (hd : |z - Z| ≤ b) :
    ‖Z⁻¹ • v - z⁻¹ • w‖ ≤ (a+b)/Z := by
  have h : Z⁻¹ • v - z⁻¹ • w =
      Z⁻¹ • ((v-w) + ((z-Z)/z) • w) := by
    rw [smul_add, smul_sub, ← mul_smul]
    have hx : Z⁻¹ * ((z-Z)/z) = Z⁻¹ - z⁻¹ := by field_simp
    rw [hx, sub_smul, ← add_sub_assoc, sub_add_cancel]
  rw [h, norm_smul, Real.norm_of_nonneg (inv_nonneg.mpr hZ.le),div_eq_inv_mul (a+b) Z]
  apply mul_le_mul_of_nonneg_left _ (inv_nonneg.mpr hZ.le)
  refine (norm_add_le _ _).trans (add_le_add hn ?_)
  rw [norm_smul,Real.norm_eq_abs,abs_div,abs_of_pos hz]
  exact ((mul_le_mul_of_nonneg_left hw (div_nonneg (abs_nonneg _) hz.le)).trans_eq
    (div_mul_cancel₀ _ hz.ne')).trans hd

theorem combine (a b R : ℝ) (h : a^2 + b^2 ≤ R^2) :
    (a+b)^2 ≤ 2*R^2 := by nlinarith [sq_nonneg (a-b)]

#print axioms local_error
#print axioms combine
end FreeDecode.Ratio
