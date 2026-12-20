import Reuse
import Envelope
import Mathlib.Algebra.Order.BigOperators.Ring.Finset

namespace SharedPrefix
open Finset
variable {I : Type} [Fintype I] {E : Type} [NormedAddCommGroup E] [NormedSpace ℝ E]

theorem prefix_certificate (p d : I → ℝ) (v : I → E) (b u S Z P ε : ℝ)
    (Y N : E)
    (hp : ∀ i, 0 ≤ p i) (hv : ∀ i, ‖v i‖ ≤ 1)
    (hb : 0 < b) (hd : ∀ i, |d i| ≤ b) (hu : ∑ i, p i * d i ^ 2 ≤ u)
    (hS : 0 ≤ S) (hZ : 0 < Z)
    (hY : ‖Y‖ ≤ Z + S * ∑ i, p i * rem (d i))
    (hP : ‖(Y - ∑ i, (S * (p i * rem (d i))) • v i) - N‖ ≤ P)
    (gate : (S * (rem b / b^2 * u) + P) / (Z + S * (rem b / b^2 * u)) ≤ ε) :
    ‖(Z + S * ∑ i, p i * rem (d i))⁻¹ • Y - (Z + S * (rem b / b^2 * u))⁻¹ • N‖ ≤ ε := by
  obtain ⟨hn, he⟩ := weighted p d b u hb hp hd hu
  have ho : ‖∑ i, (S * (p i * rem (d i))) • v i‖ ≤ S * ∑ i, p i * rem (d i) := by
    rw [mul_sum]
    refine (norm_sum_le _ _).trans (sum_le_sum ?_)
    intro i _
    have h := mul_nonneg hS (mul_nonneg (hp i) (remainder _ b hb (hd i)).1)
    rw [norm_smul, Real.norm_of_nonneg h]
    exact mul_le_of_le_one_right h (hv i)
  exact (reuse_error_extra Y _ N Z _ _ P hZ (mul_nonneg hS hn)
    (mul_le_mul_of_nonneg_left he hS) ho hY hP).trans gate

theorem uniform_gate (b S Z ε : ℝ) (hb : 0 < b) (hS : 0 ≤ S) (hZ : 0 < Z)
    (hsz : S ≤ Z) (he : 0 ≤ ε) (he1 : ε < 1)
    (small : rem b ≤ ε / (1 - ε)) :
    (S * (rem b / b^2 * b^2)) / (Z + S * (rem b / b^2 * b^2)) ≤ ε := by
  rw [div_mul_cancel₀ _ (pow_ne_zero _ hb.ne')]
  have hr : 0 ≤ rem b := (remainder b b hb (le_of_eq (abs_of_pos hb))).1
  apply ratio_le_eps _ _ _ (add_pos_of_pos_of_nonneg hZ (mul_nonneg hS hr))
  have h := (le_div_iff₀ (sub_pos.mpr he1)).mp small
  calc
    _ = S * (rem b * (1 - ε)) := by ring
    _ ≤ S * ε := mul_le_mul_of_nonneg_left h hS
    _ ≤ ε * Z := by rw [mul_comm]; exact mul_le_mul_of_nonneg_left hsz he

#print axioms prefix_certificate
#print axioms uniform_gate
end SharedPrefix
