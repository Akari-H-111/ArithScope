import Optimal
open Finset
namespace Grid
noncomputable section
variable {D : Type} [Fintype D] [DecidableEq D]
variable {X : D → Type} [∀ i, Zero (X i)] [∀ i, DecidableEq (X i)] [∀ i, Fintype (X i)]

theorem detects (f : Point X → ℝ) (h : ∀ x, coeff x f = 0) : f = 0 := by
  by_contra hn
  obtain ⟨y,hy⟩ := Function.ne_iff.mp hn
  obtain ⟨x,hx,hm⟩ := (active f).exists_min_image (fun z => (supp z).card)
    ⟨y, mem_filter.mpr ⟨mem_univ _,hy⟩⟩
  have hc := h x
  unfold coeff box at hc
  rw [sum_eq_single_of_mem (supp x) (mem_powerset.mpr Subset.rfl)] at hc
  · have eq : patch (supp x) (mask (supp x) x) 0 = x := by
      funext j
      by_cases hj : x j = 0 <;> simp [patch,mask,supp,hj]
    rw [eq] at hc
    exact (mul_ne_zero (pow_ne_zero _ (by norm_num)) (mem_filter.mp hx).2) hc
  · intro t ht hn'
    let z := patch (supp x) (mask t x) 0
    have sub : supp z ⊆ t := by
      intro j hj
      by_contra hne
      simp [z, patch, mask, supp, hne] at hj
    have hz : f z = 0 := by
      by_contra bad
      exact (not_lt_of_ge (hm z (mem_filter.mpr ⟨mem_univ _,bad⟩)))
        (lt_of_le_of_lt (card_le_card sub)
          (card_lt_card (Finset.ssubset_iff_subset_ne.mpr ⟨mem_powerset.mp ht,hn'⟩)))
    exact mul_eq_zero_of_right _ hz

theorem optimal_cells (W : Finset (Finset D)) (down : ∀ s ∈ W, ∀ t, t ⊆ s → t ∈ W) :
    ∃ extn : Label (X := X) W → Finset D,
      (∀ i, extn i ∈ W ∧ supp i.val ⊆ extn i) ∧
      valid W (fun i => cell (extn i) i.val) ∧
      IsLeast {n | ∃ rows : Label (X := X) W → Point X → ℝ, valid W rows ∧ cost W rows = n}
        (∑ i, (zeros X (extn i)).card) := by
  have ex (i : Label (X := X) W) := (W.filter fun s => supp i.val ⊆ s).exists_min_image
    (fun s => (zeros X s).card) ⟨supp i.val, mem_filter.mpr ⟨i.property,Subset.rfl⟩⟩
  choose e he opt using ex
  have h := fun i => mem_filter.mp (he i)
  exact ⟨e, h, attainable W e down h, minimum_writes W e down h
    (fun i s hs hi => opt i s (mem_filter.mpr ⟨hs,hi⟩))⟩

#print axioms detects
#print axioms optimal_cells
end
end Grid
