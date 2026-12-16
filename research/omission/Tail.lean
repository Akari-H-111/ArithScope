import Mathlib.Tactic.Abel
import Mathlib.Analysis.Normed.Module.HahnBanach
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace Omit
variable {V : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V]

/-- Z is the refined mass. D of it has no value read. The remaining true mass t is at most U. -/
theorem radius (Z D t U M : ℝ) (N B C y : V)
    (hz : 0 < Z) (ht : 0 ≤ t) (hu : t ≤ U)
    (hn : ‖N‖ ≤ (Z-D)*M) (hb : ‖B‖ ≤ D*M) (hc : ‖C‖ ≤ t*M)
    (hy : (Z+t) • y = N+B+C) :
    ‖y - (Z+U)⁻¹ • N‖ ≤ (D+U)*M / (Z+U) := by
  have pos : 0 < Z+U := by linarith
  have hnorm : ‖y‖ ≤ M := by
    apply le_of_mul_le_mul_left _ (show 0 < Z+t by linarith)
    rw [← Real.norm_of_nonneg (show 0 ≤ Z+t by linarith), ← norm_smul, hy, Real.norm_of_nonneg (show 0 ≤ Z+t by linarith)]
    linarith only [norm_add_le (N+B) C, norm_add_le N B, hn, hb, hc]
  have he : (Z+U) • (y - (Z+U)⁻¹ • N) = (U-t) • y + (B+C) := by
    rw [smul_sub, smul_inv_smul₀ pos.ne', show Z+U = U-t+(Z+t) by ring, add_smul, hy]
    abel
  apply (le_div_iff₀ pos).mpr
  rw [mul_comm, ← Real.norm_of_nonneg pos.le, ← norm_smul, Real.norm_of_nonneg pos.le, he]
  refine (norm_add_le _ _).trans ?_
  rw [norm_smul, Real.norm_of_nonneg (sub_nonneg.mpr hu)]
  linarith only [mul_le_mul_of_nonneg_left hnorm (sub_nonneg.mpr hu), norm_add_le B C, hb, hc]

theorem plan (ε L Z D U : ℝ) (hz : 0 < Z) (hu : 0 ≤ U) (he : 0 ≤ ε)
    (hl : L ≤ Z) (gate : D + (1-ε)*U ≤ ε*L) :
    (D+U)/(Z+U) ≤ ε := by
  apply (div_le_iff₀ (by linarith : 0 < Z+U)).mpr
  linarith only [gate, mul_le_mul_of_nonneg_left hl he]

theorem unavoidable (Z D U M estimate n : ℝ) :
    (D+U)*M/(Z+U) ≤ max |(n+(D+U)*M)/(Z+U) - estimate|
      |(n-(D+U)*M)/(Z+U) - estimate| := by
  rw [add_div, sub_div]
  generalize n / (Z+U) = a
  generalize (D+U)*M / (Z+U) = b
  have hm := le_max_left |a+b-estimate| |a-b-estimate|
  have hn := le_max_right |a+b-estimate| |a-b-estimate|
  linarith only [hm, hn, le_abs_self (a+b-estimate), neg_le_abs (a-b-estimate)]

#print axioms radius
#print axioms plan
#print axioms unavoidable
end Omit
