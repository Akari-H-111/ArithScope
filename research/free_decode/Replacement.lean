import Reservoir

namespace FreeDecode.Reservoir
open Finset
variable {V : Type} [NormedAddCommGroup V] [InnerProductSpace ℝ V]
variable {I : Type} [Fintype I]

/-- r is t/m. The jump is zero on a miss, and r times a difference
of feature vectors on a hit. The total hit probability is 1/r. -/
theorem replacement_budget (p : I → ℝ) (hit : I → Prop) [DecidablePred hit]
    (e μ : V) (z : I → V) (r C : ℝ)
    (hr : 0 < r)
    (hp : ∀ i, 0 ≤ p i) (h1 : ∑ i, p i = 1)
    (hs : ∑ i, (if hit i then p i else 0) = 1/r)
    (hm : ∑ i, p i • z i = μ)
    (h : ∀ i, hit i → ‖z i‖ ≤ r*(2*C))
    (h0 : ∀ i, ¬ hit i → z i = 0) :
    ∑ i, p i * ‖e + (z i - μ)‖^2 ≤ ‖e‖^2 + 4*C^2*r := by
  refine step_bound p h1 z μ e hm _ ?_
  calc
    _ ≤ ∑ i, (if hit i then p i else 0) * (r*(2*C))^2 := by
      apply sum_le_sum
      intro i _
      by_cases hi : hit i
      · rw [if_pos hi]
        exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (norm_nonneg _) (h i hi) _) (hp i)
      · simp [hi,h0 i hi]
    _ = 4*C^2*r := by
      rw [← sum_mul,hs]
      field_simp
      ring

theorem quadratic_ratio (n m t : ℝ) (h : 0 < n) (hm : 0 < m) (ht : 0 ≤ t) (htn : t ≤ n) :
    (t * (t+1)) / (m*n^2) ≤ (1+1/n)/m := by
  have he := mul_le_mul htn (add_le_add_left htn 1) (by linarith) h.le
  field_simp
  nlinarith

#print axioms replacement_budget
#print axioms quadratic_ratio
end FreeDecode.Reservoir
