import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

namespace FreeDecode.Reservoir
open Finset
variable {V : Type} [NormedAddCommGroup V] [InnerProductSpace ℝ V]
variable {I : Type} [Fintype I]

/-- One conditional expectation. The current contents, new point, and old
error may all depend on past draws. Only the next replacement is random. -/
theorem centered_step (p : I → ℝ) (hp : ∑ i, p i = 1)
    (z : I → V) (μ e : V) (hm : ∑ i, p i • z i = μ) :
    ∑ i, p i * ‖e + (z i - μ)‖^2 =
      ‖e‖^2 + ∑ i, p i * ‖z i‖^2 - ‖μ‖^2 := by
  have dot (x : V) : ∑ i, p i * inner ℝ x (z i) = inner ℝ x μ := by
    calc
      _ = inner ℝ x (∑ i, p i • z i) := by
        rw [inner_sum]
        simp only [real_inner_smul_right]
      _ = _ := by rw [hm]
  calc
    _ = ∑ i, (p i * (‖e‖^2 - 2 * inner ℝ e μ + ‖μ‖^2)
       + 2 * (p i * inner ℝ e (z i)) + p i * ‖z i‖^2 - 2 * (p i * inner ℝ μ (z i))) := by
      apply sum_congr rfl
      intro i _
      rw [norm_add_sq_real,inner_sub_right,norm_sub_sq_real]
      have hc : inner ℝ (z i) μ = inner ℝ μ (z i) := real_inner_comm _ _
      rw [hc]
      ring
    _ = _ := by
      simp only [sum_add_distrib,sum_sub_distrib,← mul_sum,← sum_mul,hp,dot,real_inner_self_eq_norm_sq]
      ring

theorem step_bound (p : I → ℝ) (hp : ∑ i, p i = 1)
    (z : I → V) (μ e : V) (hm : ∑ i, p i • z i = μ)
    (B : ℝ) (hz : ∑ i, p i * ‖z i‖^2 ≤ B) :
    ∑ i, p i * ‖e + (z i - μ)‖^2 ≤ ‖e‖^2 + B := by
  rw [centered_step p hp z μ e hm]
  linarith [sq_nonneg ‖μ‖]

/-- Accumulate the second-moment increments after the reservoir fills. -/
theorem accumulate (a : ℕ → ℝ) (c : ℝ) (m : ℕ) (h : a m = 0)
    (step : ∀ i ≥ m, a (i+1) ≤ a i + c * (i+1 : ℕ)) (n : ℕ) (hn : m ≤ n) :
    2*a n ≤ c * (n*(n+1:ℝ) - m*(m+1:ℝ)) := by
  induction n, hn using Nat.le_induction with
  | base => simp [h]
  | succ j hj ih =>
    have hs := step j hj
    push_cast at hs ⊢
    linarith only [hs,ih]

#print axioms centered_step
#print axioms step_bound
#print axioms accumulate
end FreeDecode.Reservoir
