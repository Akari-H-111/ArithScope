import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum

namespace ArithScope.Collision

def positive : List ℤ := [-764, 268, -1698, 0, 0]
def negative : List ℤ := [-60, -1188, -1170, -1232, 1456]

def histogram (keys : List ℤ) (i r : Fin 16) : ℕ :=
  ((keys.map (fun t => t % ((i.val : ℤ) + 1))).count (r.val : ℤ))

set_option maxRecDepth 100000 in
set_option maxHeartbeats 3000000 in
theorem residue_collision : ∀ i r, histogram positive i r = histogram negative i r := by
  decide +kernel

set_option maxRecDepth 100000 in
set_option maxHeartbeats 3000000 in
theorem lag_collision : ∀ i r,
    histogram [0, 0, 1698, 1996, 2644] i r =
    histogram [60, 1170, 1188, 1456, 2464] i r := by
  decide +kernel

#print axioms lag_collision

theorem fixed_target_lower {I J : Type} [Fintype I]
    (F w v : I → ℝ) (A : J → I → ℝ)
    (erase : ∀ j, ∑ i, A j i * (w i * v i) = 0)
    (decode : (J → ℝ) → (J → ℝ) → ℝ) :
    let observe := fun u : I → ℝ => fun j => ∑ i, A j i * (w i * u i)
    let target := fun u : I → ℝ => (∑ i, F i * (w i * u i)) / ∑ i, F i * w i
    let mass := fun j => ∑ i, A j i * w i
    observe v = observe (-v) ∧
      |target v| ≤ max |target v - decode mass (observe v)| |target (-v) - decode mass (observe (-v))| := by
  intro observe target mass
  have same : observe v = observe (-v) := by
    funext j
    simp only [observe, Pi.neg_apply, mul_neg, Finset.sum_neg_distrib, erase, neg_zero]
  have flip : target (-v) = -target v := by
    simp only [target, Pi.neg_apply, mul_neg, Finset.sum_neg_distrib, neg_div]
  refine ⟨same, ?_⟩
  rw [flip, ← same]
  generalize target v = t
  generalize decode mass (observe v) = z
  have h : |(t-z) - (-t-z)| ≤ |t-z| + |-t-z| := abs_sub _ _
  rw [show t-z-(-t-z) = t+t by ring, ← two_mul, abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 2)] at h
  linarith [le_max_left |t-z| |-t-z|, le_max_right |t-z| |-t-z|]

#print axioms residue_collision
#print axioms fixed_target_lower

end ArithScope.Collision
