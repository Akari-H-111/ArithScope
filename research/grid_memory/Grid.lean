import Mathlib.LinearAlgebra.Matrix.Determinant.Basic
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Real.Basic

open Finset
namespace Grid
noncomputable section

variable {D : Type} [Fintype D] [DecidableEq D]
variable {X : D → Type} [∀ i, Zero (X i)] [∀ i, DecidableEq (X i)]
abbrev Point (X : D → Type) := ∀ i, X i

def supp (x : Point X) := univ.filter fun i => x i ≠ 0

def mask (s : Finset D) (x : Point X) : Point X := fun i => if i ∈ s then x i else 0

def patch (s : Finset D) (x y : Point X) : Point X := fun i => if i ∈ s then x i else y i

def box (s : Finset D) (x y : Point X) (f : Point X → ℝ) :=
  ∑ t ∈ s.powerset, (-1:ℝ)^t.card * f (patch s (mask t x) y)

omit [Fintype D] [∀ i, DecidableEq (X i)] in
theorem vanish (s : Finset D) (x y : Point X) (f : Point X → ℝ)
    (i : D) (hi : i ∈ s) (hf : ∀ a b, (∀ j, j ≠ i → a j = b j) → f a = f b) :
    box s x y f = 0 := by
  unfold box
  conv_lhs => arg 1; rw [← insert_erase hi]
  rw [sum_powerset_insert (notMem_erase i s), ← sum_add_distrib]
  apply sum_eq_zero
  intro t ht
  have h : i ∉ t := fun h => (notMem_erase i s) (mem_powerset.mp ht h)
  rw [card_insert_of_notMem h, pow_succ]
  have eq : f (patch s (mask (insert i t) x) y) = f (patch s (mask t x) y) := by
    apply hf
    intro j hj
    simp [patch, mask, hj]
  rw [eq, mul_neg_one, neg_mul, add_neg_cancel]

omit [∀ i, DecidableEq (X i)] in
theorem step (s : Finset D) (x y : Point X) (f : Point X → ℝ) (i : D)
    (hi : i ∉ s) :
    box (insert i s) (patch s x (mask {i} y)) y f =
    box s x (mask {i}ᶜ y) f - box s x y f := by
  unfold box
  rw [sum_powerset_insert hi, sub_eq_add_neg, ← sum_neg_distrib]
  congr 1
  · apply sum_congr rfl
    intro t ht
    congr 2
    funext j
    by_cases hj : j = i
    · subst j
      have h : i ∉ t := fun h => hi (mem_powerset.mp ht h)
      simp [patch, mask, hi, h]
    · by_cases hs : j ∈ s <;> simp [patch, mask, hj, hs]
  · apply sum_congr rfl
    intro t ht
    have h : i ∉ t := fun h => hi (mem_powerset.mp ht h)
    rw [card_insert_of_notMem h, pow_succ, mul_neg_one, neg_mul]
    congr 3
    funext j
    by_cases hj : j = i
    · subst j; simp [patch, mask, hi]
    · by_cases hs : j ∈ s <;> simp [patch, mask, hj, hs]

def coeff (x : Point X) (f : Point X → ℝ) := box (supp x) x 0 f

theorem persistent (f : Point X → ℝ) (x : Point X)
    (h : ∀ z, supp x ⊂ supp z → coeff z f = 0) (y : Point X) :
    box (supp x) x y f = coeff x f := by
  generalize he : (supp y \ supp x).card = n
  induction n using Nat.strong_induction_on generalizing x y with
  | h n ih =>
    by_cases hsub : supp y ⊆ supp x
    · unfold coeff box
      apply sum_congr rfl
      intro t _
      congr 2
      funext j
      by_cases hj : j ∈ supp x
      · simp [patch, hj]
      · have hz : y j = 0 := by
          by_contra hne
          exact hj (hsub (by simp [supp, hne]))
        simp [patch, hj, hz]
    obtain ⟨i, hi, hx⟩ := not_subset.mp hsub
    let z := patch (supp x) x (mask {i} y)
    have hz : supp z = insert i (supp x) := by
      ext j
      by_cases hj : j = i
      · subst j
        have hy : y i ≠ 0 := by simpa [supp] using hi
        simp only [supp, mem_filter, mem_univ, true_and] at hx ⊢
        simp [z, patch, mask, supp, hx, hy]
      · by_cases hm : j ∈ supp x
        · have hh : x j ≠ 0 := by simpa [supp] using hm
          simp [z, supp, patch, hh]
        · have hh : x j = 0 := by simpa [supp] using hm
          simp [z, supp, patch, hh, mask, hj]
    have lt : supp x ⊂ supp z := hz.symm ▸ ssubset_insert hx
    have hi' := mem_sdiff.mpr ⟨hi,hx⟩
    have jump := card_erase_lt_of_mem hi'
    rw [he] at jump
    have eq1 : supp y \ supp z = (supp y \ supp x).erase i := by
      rw [hz]
      ext; simp; tauto
    have eq2 : supp (mask {i}ᶜ y) \ supp x = (supp y \ supp x).erase i := by
      ext j
      by_cases hj : j = i <;> simp [mask, supp, hj]
    have h1 := ih _ jump z (fun w hw => h w (lt.trans hw)) y (congrArg Finset.card eq1)
    have h2 := ih _ jump x h (mask {i}ᶜ y) (congrArg Finset.card eq2)
    rw [h z lt, hz] at h1
    have e := step (supp x) x y f i hx
    rw [show patch (supp x) x (mask {i} y) = z from rfl, h1, h2] at e
    exact (sub_eq_zero.mp e.symm).symm

end
end Grid
